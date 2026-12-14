import os
import json
import time
import ccxt
import pandas as pd
import numpy as np
import requests
from datetime import datetime, timedelta, timezone

if os.path.exists(".env"):
    with open(".env", encoding="utf-8") as f:
        for line in f:
            if "=" in line and not line.startswith("#"):
                k, v = line.strip().split("=", 1)
                os.environ[k] = v

TELEGRAM_TOKEN = os.getenv("TELEGRAM_TOKEN")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID")
HISTORIAL_FILE = "historial_alertas.json"
TZ_ARG = timezone(timedelta(hours=-3))


def formatear_precio(valor):
    if valor >= 1000:
        texto = f"{valor:,.2f}"
    elif valor >= 1:
        texto = f"{valor:,.4f}".rstrip("0").rstrip(".")
        if "." not in texto:
            texto += ".00"
        elif len(texto.split(".")[1]) == 1:
            texto += "0"
    else:
        texto = f"{valor:.6g}"
    return texto.replace(",", "X").replace(".", ",").replace("X", ".")


def enviar_telegram(mensaje):
    if not TELEGRAM_TOKEN or not TELEGRAM_CHAT_ID:
        print("Faltan configurar TELEGRAM_TOKEN o TELEGRAM_CHAT_ID")
        return
    url = "https://api.telegram.org" + chr(47) + "bot" + str(TELEGRAM_TOKEN) + "/sendMessage"
    payload = {
        "chat_id": TELEGRAM_CHAT_ID,
        "text": mensaje,
        "parse_mode": "HTML",
        "disable_web_page_preview": True,
    }
    try:
        r = requests.post(url, json=payload, timeout=10)
        if r.status_code == 200:
            print("Mensaje enviado a Telegram correctamente.")
        else:
            print(f"Error Telegram ({r.status_code}): {r.text}")
    except Exception as e:
        print(f"Error enviando a Telegram: {e}")


def cargar_historial():
    if os.path.exists(HISTORIAL_FILE):
        try:
            with open(HISTORIAL_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return {}
    return {}


def guardar_historial(historial):
    with open(HISTORIAL_FILE, "w", encoding="utf-8") as f:
        json.dump(historial, f, indent=2)


def ya_alertado(historial, clave, minutos_espera):
    ahora = datetime.now(timezone.utc)
    if clave in historial:
        ultima = datetime.fromisoformat(historial[clave])
        if ahora - ultima < timedelta(minutes=minutos_espera):
            return True
    return False


def obtener_velas_seguro(exchange, symbol, timeframe, limit=230, intentos=3):
    for intento in range(intentos):
        try:
            if timeframe == "3h":
                ohlcv_1h = exchange.fetch_ohlcv(symbol, timeframe="1h", limit=limit * 3)
                if not ohlcv_1h:
                    return []
                df_1h = pd.DataFrame(ohlcv_1h, columns=["timestamp", "open", "high", "low", "close", "volume"])
                df_1h["dt"] = pd.to_datetime(df_1h["timestamp"], unit="ms", utc=True)
                df_1h = df_1h.set_index("dt")
                df_3h = df_1h.resample("3h").agg({
                    "timestamp": "first",
                    "open": "first",
                    "high": "max",
                    "low": "min",
                    "close": "last",
                    "volume": "sum"
                }).dropna()
                return df_3h[["timestamp", "open", "high", "low", "close", "volume"]].values.tolist()
            return exchange.fetch_ohlcv(symbol, timeframe=timeframe, limit=limit)
        except Exception as e:
            if intento < intentos - 1:
                time.sleep(2.0)
            else:
                raise e


def calcular_indicadores(df):
    df["ema10"] = df["close"].ewm(span=10, adjust=False).mean()
    df["ema30"] = df["close"].ewm(span=30, adjust=False).mean()
    df["ema55"] = df["close"].ewm(span=55, adjust=False).mean()
    df["ema200"] = df["close"].ewm(span=200, adjust=False).mean()

    length = 20
    mult_bb = 2.0
    mult_kc = 1.5

    basis = df["close"].rolling(window=length).mean()
    dev = mult_bb * df["close"].rolling(window=length).std(ddof=0)
    upper_bb = basis + dev
    lower_bb = basis - dev

    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - df["close"].shift(1)).abs()
    tr3 = (df["low"] - df["close"].shift(1)).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    rangema = tr.rolling(window=length).mean()
    ma_kc = df["close"].rolling(window=length).mean()
    upper_kc = ma_kc + rangema * mult_kc
    lower_kc = ma_kc - rangema * mult_kc

    df["sqz_on"] = (lower_bb > lower_kc) & (upper_bb < upper_kc)
    df["sqz_off"] = (lower_bb < lower_kc) & (upper_bb > upper_kc)

    highest_h = df["high"].rolling(window=length).max()
    lowest_l = df["low"].rolling(window=length).min()
    avg_hl = (highest_h + lowest_l) / 2
    avg_hl_sma = (avg_hl + basis) / 2
    delta = df["close"] - avg_hl_sma

    def linreg(series):
        y = series.values
        x = np.arange(len(y))
        if np.isnan(y).any():
            return np.nan
        m, b = np.polyfit(x, y, 1)
        return m * (len(y) - 1) + b

    df["sqz_val"] = delta.rolling(window=length).apply(linreg, raw=False)

    delta_rsi = df["close"].diff()
    gain = (delta_rsi.where(delta_rsi > 0, 0)).ewm(alpha=1 / 14, adjust=False).mean()
    loss = (-delta_rsi.where(delta_rsi < 0, 0)).ewm(alpha=1 / 14, adjust=False).mean()
    rs = gain / loss
    df["rsi"] = 100 - (100 / (1 + rs))

    df["atr"] = tr.ewm(alpha=1 / 14, adjust=False).mean()
    up_move = df["high"] - df["high"].shift(1)
    down_move = df["low"].shift(1) - df["low"]
    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)

    plus_di = 100 * (pd.Series(plus_dm, index=df.index).ewm(alpha=1 / 14, adjust=False).mean() / df["atr"])
    minus_di = 100 * (pd.Series(minus_dm, index=df.index).ewm(alpha=1 / 14, adjust=False).mean() / df["atr"])
    dx = (abs(plus_di - minus_di) / (plus_di + minus_di)) * 100
    df["adx"] = dx.ewm(alpha=1 / 14, adjust=False).mean()

    df["vol_sma"] = df["volume"].rolling(window=20).mean()
    df["rvol"] = df["volume"] / df["vol_sma"]

    tp = (df["high"] + df["low"] + df["close"]) / 3
    df["vwap20"] = (tp * df["volume"]).rolling(window=20).sum() / df["volume"].rolling(window=20).sum()

    return df


def evaluar_senales_spot(df, timeframe="4h"):
    v = df.iloc[-2]
    prev = df.iloc[-3]
    prev2 = df.iloc[-4]
    precio = v["close"]

    adx_ok = v["adx"] > 18
    vol_ok = v["rvol"] >= 0.85

    # 1. Tendencia Alcista
    emas_bull = precio > v["ema200"] and v["ema10"] > v["ema30"] > v["ema55"]
    sqz_bull = (
        v["sqz_val"] > 0
        and v["sqz_val"] > prev["sqz_val"]
        and (prev["sqz_on"] or prev["sqz_val"] <= 0 or prev2["sqz_val"] <= 0)
    )
    rsi_bull = 45 <= v["rsi"] <= 72
    if emas_bull and sqz_bull and adx_ok and vol_ok and rsi_bull:
        return "TENDENCIA"

    # 2. Retroceso a EMA 10 en Tendencia Alcista
    tendencia_fondo = precio > v["ema55"] and v["ema55"] > v["ema200"]
    retroceso_ema10 = (prev["low"] <= prev["ema10"] or prev["close"] < prev["ema10"]) and (precio > v["ema10"])
    inicio_valle_verde = (
        v["sqz_val"] > 0
        and v["sqz_val"] > prev["sqz_val"]
        and (prev["sqz_val"] <= 0 or prev["sqz_val"] <= prev2["sqz_val"])
    )
    adx_fuerte_subiendo = v["adx"] > 23 and v["adx"] > prev["adx"]
    adx_tomando_fuerza = v["adx"] <= 23 and v["adx"] > prev["adx"] and prev["adx"] > prev2["adx"]
    if tendencia_fondo and retroceso_ema10 and inicio_valle_verde and (adx_fuerte_subiendo or adx_tomando_fuerza) and vol_ok:
        return "PULLBACK_EMA10"

    # 3. Rebote en Tendencia Bajista
    contexto_bajista = precio < v["ema55"] and v["ema55"] < v["ema200"]
    altos_mas_altos = v["high"] > prev["high"] and prev["high"] > prev2["high"]
    sube_a_ema10 = precio > v["ema10"] and (prev["close"] <= prev["ema10"] or prev2["close"] <= prev2["ema10"])
    valle_verde_activo = v["sqz_val"] > 0 and v["sqz_val"] > prev["sqz_val"]
    adx_sin_fuerza = v["adx"] < 23 or v["adx"] < prev["adx"]
    if contexto_bajista and altos_mas_altos and sube_a_ema10 and valle_verde_activo and adx_sin_fuerza and vol_ok:
        return "REBOTE_BAJISTA"

    # 4. Posible Rebote Corto en 4H
    if timeframe == "4h":
        debajo_emas = precio < v["ema30"] and precio < v["ema55"]
        giro_valle_rojo = (
            v["sqz_val"] < 0
            and v["sqz_val"] > prev["sqz_val"]
            and prev["sqz_val"] > prev2["sqz_val"]
        )
        rsi_sobreventa = 24 <= v["rsi"] <= 43 and v["rsi"] > prev["rsi"]
        vela_reaccion = precio > prev["close"] and v["rvol"] >= 1.0
        if debajo_emas and giro_valle_rojo and rsi_sobreventa and vela_reaccion:
            return "REBOTE_CORTO_4H"

    return None


def calcular_niveles_operacion(df, senal):
    sub = df.iloc[:-1].tail(30)
    v = sub.iloc[-1]
    precio = v["close"]
    atr = v["atr"]

    # Ajuste por zona de liquidación 100x Leviathan para compra óptima en Spot
    max_reciente = sub["high"].max()
    liq_100x = max_reciente * 0.99
    if liq_100x < precio and (precio - liq_100x) / precio <= 0.012:
        entrada = (precio + liq_100x) / 2
    else:
        entrada = precio

    if senal == "REBOTE_CORTO_4H":
        techo_ema10 = v["ema10"] if v["ema10"] > entrada * 1.012 else entrada + (atr * 1.1)
        techo_ema30 = v["ema30"] if v["ema30"] > techo_ema10 * 1.01 else techo_ema10 + (atr * 1.1)
        salida_1 = techo_ema10
        salida_2 = techo_ema30
        stop_loss = min(sub.tail(5)["low"].min() * 0.995, entrada - (atr * 0.9))

    elif senal == "REBOTE_BAJISTA":
        dist_ema55_pct = ((v["ema55"] - entrada) / entrada) * 100
        alto_anterior = df.iloc[-15:-2]["high"].max()
        if dist_ema55_pct <= 8.0 and v["ema55"] > entrada:
            salida_1 = v["ema55"]
            salida_2 = max(alto_anterior, entrada + atr * 2.5)
        else:
            salida_1 = alto_anterior if alto_anterior > entrada else entrada + (atr * 1.8)
            salida_2 = v["ema55"] if v["ema55"] > salida_1 else salida_1 + (atr * 1.5)
        stop_loss = entrada - (atr * 1.2)

    elif senal == "PULLBACK_EMA10":
        salida_1 = entrada + (atr * 1.8)
        salida_2 = entrada + (atr * 3.2)
        stop_loss = min(entrada - (atr * 1.4), v["ema30"] * 0.995)

    else:
        salida_1 = entrada + (atr * 2.0)
        salida_2 = entrada + (atr * 3.8)
        stop_loss = min(entrada - (atr * 1.5), v["ema30"] * 0.995)

    if stop_loss >= entrada:
        stop_loss = entrada - (atr * 1.0)
    if salida_1 <= entrada:
        salida_1 = entrada + (atr * 1.2)
    if salida_2 <= salida_1:
        salida_2 = salida_1 + (atr * 1.2)

    return entrada, salida_1, salida_2, stop_loss


def confirmar_marco_menor(exchange, symbol, timeframe_principal):
    # 1. Confirmación del marco menor (4H mira 1H | 1D mira 4H)
    tf_menor = "1h" if timeframe_principal == "4h" else "4h"
    try:
        ohlcv_menor = obtener_velas_seguro(exchange, symbol, timeframe=tf_menor, limit=220)
        if ohlcv_menor and len(ohlcv_menor) >= 205:
            df_menor = pd.DataFrame(ohlcv_menor, columns=["timestamp", "open", "high", "low", "close", "volume"])
            df_menor = calcular_indicadores(df_menor)
            vr = df_menor.iloc[-2]
            ok_menor = vr["close"] > vr["ema10"] or vr["sqz_val"] > df_menor.iloc[-3]["sqz_val"]
            if not ok_menor:
                return False
    except Exception:
        pass

    # 2. Confirmación del marco mayor (4H mira 1D | 1D mira 1W Semanal)
    tf_mayor = "1d" if timeframe_principal == "4h" else "1w"
    limit_mayor = 220 if tf_mayor == "1d" else 60
    min_velas = 60 if tf_mayor == "1d" else 25

    try:
        ohlcv_mayor = obtener_velas_seguro(exchange, symbol, timeframe=tf_mayor, limit=limit_mayor)
        if ohlcv_mayor and len(ohlcv_mayor) >= min_velas:
            df_mayor = pd.DataFrame(ohlcv_mayor, columns=["timestamp", "open", "high", "low", "close", "volume"])
            df_mayor = calcular_indicadores(df_mayor)
            vm = df_mayor.iloc[-2]
            prev_m = df_mayor.iloc[-3]

            # Marco mayor sano: sobre EMA10 con momentum subiendo, o sobre EMA30/EMA55
            sobre_ema10_subiendo = vm["close"] > vm["ema10"] and vm["sqz_val"] >= prev_m["sqz_val"]
            sobre_tendencia = vm["close"] > vm["ema30"] and vm["close"] > vm["ema55"]
            if not (sobre_ema10_subiendo or sobre_tendencia):
                return False
    except Exception:
        pass

    return True
     
def generar_informe_btc(exchange):
    print("Analizando brújula BTC/USDT en 1h, 2h, 3h, 4h y 1d...")
    tfs = ["1h", "2h", "3h", "4h", "1d"]
    lineas_tf = []
    entradas_activas = []
    precio_btc = 0.0
    tendencia_4h = "NEUTRAL"

    try:
        ticker_btc = exchange.fetch_ticker("BTC/USDT")
        if ticker_btc and ticker_btc.get("last"):
            precio_btc = float(ticker_btc["last"])
    except Exception:
        pass

    for tf in tfs:
        try:
            ohlcv = obtener_velas_seguro(exchange, "BTC/USDT", timeframe=tf, limit=230)
            if not ohlcv or len(ohlcv) < 205:
                lineas_tf.append(f"• <b>{tf.upper()}:</b> Sin datos")
                continue

            df = pd.DataFrame(ohlcv, columns=["timestamp", "open", "high", "low", "close", "volume"])
            df = calcular_indicadores(df)
            v = df.iloc[-2]

            if precio_btc == 0:
                precio_btc = v["close"]

            senal = evaluar_senales_spot(df, timeframe=tf)
            if senal == "REBOTE_CORTO_4H":
                entradas_activas.append(f"{tf.upper()} (Rebote corto)")
                estado_txt = "🟡 POSIBLE REBOTE"
            elif senal:
                entradas_activas.append(tf.upper())
                estado_txt = "🟢 ENTRADA"
            else:
                estado_txt = "Esperar"

            if v["close"] > v["ema55"] and v["close"] > v["ema200"]:
                dir_ema = "Alcista"
            elif v["close"] < v["ema55"] and v["close"] < v["ema200"]:
                dir_ema = "Bajista"
            else:
                dir_ema = "Rango"

            if tf == "4h":
                tendencia_4h = dir_ema

            lineas_tf.append(f"• <b>{tf.upper()}:</b> {dir_ema} | {estado_txt}")
            time.sleep(0.3)
        except Exception as e:
            print(f"Error leyendo BTC {tf}: {e}")
            lineas_tf.append(f"• <b>{tf.upper()}:</b> Sin datos")

    ahora_arg = datetime.now(TZ_ARG).strftime("%d/%m/%Y · %H:%M h")
    resumen_entradas = (
        f"🟢 Entradas activas: {', '.join(entradas_activas)}"
        if entradas_activas
        else "Entradas activas: Ninguna por ahora"
    )

    msg_btc = (
        f"▪️ <b>BRÚJULA BITCOIN (BTC/USDT)</b>\n"
        f"SPOT\n\n"
        f"{ahora_arg}\n\n"
        f"🟢 Contexto 4H: <b>{tendencia_4h}</b> | Precio: {formatear_precio(precio_btc)}\n"
        f"{resumen_entradas}\n"
        f"────────────────────\n\n"
        + "\n".join(lineas_tf)
        + "\n────────────────────"
    )
    enviar_telegram(msg_btc)
    return tendencia_4h


MIS_MONEDAS = ["BTC", "ETH", "NEO", "ADA", "DOT", "XRP", "SOL", "LINK"]


def crear_exchange():
    ex = ccxt.bingx({
        "enableRateLimit": True,
        "options": {"defaultType": "spot"},
    })
    ex.load_markets()
    return ex

def obtener_top_pares(exchange):
    tickers = exchange.fetch_tickers()
    pares_volumen = []
    pares_ganadoras = []
    prefijos_excluir = ("NCSK", "NCCO", "NCFX", "NCID")
    monedas_estables = ("USDC/USDT", "FDUSD/USDT", "TUSD/USDT", "USDP/USDT", "BUSD/USDT", "DAI/USDT", "EUR/USDT")

    for symbol, data in tickers.items():
        if symbol.startswith(prefijos_excluir) or symbol.startswith(monedas_estables):
            continue
        vol = data.get("quoteVolume")
        if not vol or float(vol) < 100000:  # Filtro mínimo 100k USDT para evitar monedas sin liquidez
            continue
        if symbol.endswith("/USDT") and ":" not in symbol:
            pares_volumen.append((symbol, float(vol)))
            pct = data.get("percentage")
            if pct is not None and float(pct) > 0:
                pares_ganadoras.append((symbol, float(pct)))

    # 1. Top 150 por volumen
    pares_volumen.sort(key=lambda item: item[1], reverse=True)
    lista_final = [p[0] for p in pares_volumen[:150]]

    # 2. Top 30 que más suben en el día (Top Gainers)
    pares_ganadoras.sort(key=lambda item: item[1], reverse=True)
    for sym, _ in pares_ganadoras[:30]:
        if sym not in lista_final:
            lista_final.append(sym)

    # 3. Tus monedas fijas siempre incluidas
    for moneda in MIS_MONEDAS:
        simbolo_obj = f"{moneda}/USDT"
        if simbolo_obj in tickers and simbolo_obj not in lista_final:
            lista_final.append(simbolo_obj)

    return lista_final

def escanear_bingx_spot(exchange, top150, timeframe):
    cooldown_map = {"4h": 240, "1d": 1440}
    cooldown_min = cooldown_map.get(timeframe, 240)

    print(f"Iniciando escaneo BINGX SPOT ({timeframe}) sobre {len(top150)} pares...")
    historial = cargar_historial()
    alertas_enviadas = 0

    for symbol in top150:
        try:
            ohlcv = obtener_velas_seguro(exchange, symbol, timeframe=timeframe, limit=230)
            if not ohlcv or len(ohlcv) < 210:
                continue

            df = pd.DataFrame(ohlcv, columns=["timestamp", "open", "high", "low", "close", "volume"])
            df = calcular_indicadores(df)

            senal = evaluar_senales_spot(df, timeframe=timeframe)
            if not senal:
                time.sleep(0.25)
                continue

            if not confirmar_marco_menor(exchange, symbol, timeframe):
                time.sleep(0.25)
                continue

            clave = f"BINGX_SPOT_{timeframe}_{symbol}_{senal}"
            if not ya_alertado(historial, clave, cooldown_min):
                entrada, salida_1, _, stop_loss = calcular_niveles_operacion(df, senal)
                ahora_arg = datetime.now(TZ_ARG).strftime("%d/%m/%Y · %H:%M h")

                if senal == "REBOTE_CORTO_4H":
                    encabezado = "▪️ <b>POSIBLE REBOTE CORTO</b>"
                    icono = "🟡"
                    texto_temp = "4 Horas (Tiempo estimado de la operación: 12 a 36 horas)"
                elif timeframe == "4h":
                    encabezado = "▪️ <b>ACTIVACIÓN DEL INDICADOR</b>"
                    icono = "🟢"
                    texto_temp = "4 Horas (Tiempo estimado de la operación: 1 a 3 días)"
                else:
                    encabezado = "▪️ <b>ACTIVACIÓN DEL INDICADOR</b>"
                    icono = "🟢"
                    texto_temp = "Diaria (Tiempo estimado de la operación: 7 a 11 días)"

                    msg = (
                    f"{encabezado}\n"
                    f"SPOT\n\n"
                    f"{ahora_arg}\n\n"
                    f"{icono} <b>Activo:</b> {symbol}\n\n"
                    f"<b>Temporalidad:</b> {texto_temp}\n"
                    f"────────────────────\n\n"
                    f"<b>Precio de entrada sugerido:</b> {formatear_precio(entrada)}\n\n"
                    f"<b>Precio de salida aproximada:</b> {formatear_precio(salida_1)}\n\n"
                    f"<b>Precio de recompra aproximada:</b> {formatear_precio(stop_loss)}\n"
                    f"──────────────────"
                )
                enviar_telegram(msg)
                historial[clave] = datetime.now(timezone.utc).isoformat()
                alertas_enviadas += 1
                print(f"[BINGX SPOT] Alerta {senal} enviada: {symbol} ({timeframe})")

            time.sleep(0.25)
        except Exception as e:
            print(f"[BINGX SPOT] Error analizando {symbol}: {e}")

    guardar_historial(historial)
    print(f"[BINGX SPOT] Escaneo ({timeframe}) finalizado. Alertas enviadas: {alertas_enviadas}")

def evaluar_senales_futuros_1h(df):
    v = df.iloc[-2]
    prev = df.iloc[-3]
    prev2 = df.iloc[-4]
    precio = v["close"]

    adx_ok = v["adx"] > 18
    vol_ok = v["rvol"] >= 0.85

    # --- LONG 1: Tendencia Alcista ---
    emas_bull = precio > v["ema200"] and v["ema10"] > v["ema30"] > v["ema55"]
    sqz_bull = (
        v["sqz_val"] > 0
        and v["sqz_val"] > prev["sqz_val"]
        and (prev["sqz_on"] or prev["sqz_val"] <= 0 or prev2["sqz_val"] <= 0)
    )
    rsi_bull = 45 <= v["rsi"] <= 72
    if emas_bull and sqz_bull and adx_ok and vol_ok and rsi_bull:
        return "LONG", "TENDENCIA"

    # --- LONG 2: Retroceso a EMA 10 en Tendencia Alcista ---
    tendencia_fondo = precio > v["ema55"] and v["ema55"] > v["ema200"]
    retroceso_ema10 = (prev["low"] <= prev["ema10"] or prev["close"] < prev["ema10"]) and (precio > v["ema10"])
    inicio_valle_verde = (
        v["sqz_val"] > 0
        and v["sqz_val"] > prev["sqz_val"]
        and (prev["sqz_val"] <= 0 or prev["sqz_val"] <= prev2["sqz_val"])
    )
    adx_fuerte_subiendo = v["adx"] > 23 and v["adx"] > prev["adx"]
    adx_tomando_fuerza = v["adx"] <= 23 and v["adx"] > prev["adx"] and prev["adx"] > prev2["adx"]
    if tendencia_fondo and retroceso_ema10 and inicio_valle_verde and (adx_fuerte_subiendo or adx_tomando_fuerza) and vol_ok:
        return "LONG", "PULLBACK_EMA10"

    # --- LONG 3: Rebote en Tendencia Bajista ---
    contexto_bajista = precio < v["ema55"] and v["ema55"] < v["ema200"]
    altos_mas_altos = v["high"] > prev["high"] and prev["high"] > prev2["high"]
    sube_a_ema10 = precio > v["ema10"] and (prev["close"] <= prev["ema10"] or prev2["close"] <= prev2["ema10"])
    valle_verde_activo = v["sqz_val"] > 0 and v["sqz_val"] > prev["sqz_val"]
    adx_sin_fuerza = v["adx"] < 23 or v["adx"] < prev["adx"]
    if contexto_bajista and altos_mas_altos and sube_a_ema10 and valle_verde_activo and adx_sin_fuerza and vol_ok:
        return "LONG", "REBOTE_BAJISTA"

    # --- SHORT 1: Tendencia Bajista ---
    emas_bear = precio < v["ema200"] and v["ema10"] < v["ema30"] < v["ema55"]
    sqz_bear = (
        v["sqz_val"] < 0
        and v["sqz_val"] < prev["sqz_val"]
        and (prev["sqz_on"] or prev["sqz_val"] >= 0 or prev2["sqz_val"] >= 0)
    )
    rsi_bear = 28 <= v["rsi"] <= 55
    if emas_bear and sqz_bear and adx_ok and vol_ok and rsi_bear:
        return "SHORT", "TENDENCIA_BEAR"

    # --- SHORT 2: Retroceso al alza a EMA 10 en Tendencia Bajista ---
    tendencia_fondo_bear = precio < v["ema55"] and v["ema55"] < v["ema200"]
    retroceso_ema10_bear = (prev["high"] >= prev["ema10"] or prev["close"] > prev["ema10"]) and (precio < v["ema10"])
    inicio_valle_rojo = (
        v["sqz_val"] < 0
        and v["sqz_val"] < prev["sqz_val"]
        and (prev["sqz_val"] >= 0 or prev["sqz_val"] >= prev2["sqz_val"])
    )
    if tendencia_fondo_bear and retroceso_ema10_bear and inicio_valle_rojo and (adx_fuerte_subiendo or adx_tomando_fuerza) and vol_ok:
        return "SHORT", "PULLBACK_EMA10_BEAR"

    return None, None

def calcular_niveles_futuros(df, direccion, tipo):
    sub = df.iloc[:-1].tail(30)
    v = sub.iloc[-1]
    precio = v["close"]
    atr = v["atr"]

    if direccion == "LONG":
        entrada, salida_1, salida_2, stop_loss = calcular_niveles_operacion(df, tipo)
        return entrada, salida_1, salida_2, stop_loss
    else:
        min_reciente = sub["low"].min()
        liq_short_100x = min_reciente * 1.01
        if liq_short_100x > precio and (liq_short_100x - precio) / precio <= 0.012:
            entrada = (precio + liq_short_100x) / 2
        else:
            entrada = precio

        salida_1 = entrada - (atr * 1.8)
        salida_2 = entrada - (atr * 3.2)
        stop_loss = max(entrada + (atr * 1.4), v["ema30"] * 1.005)
        if stop_loss <= entrada:
            stop_loss = entrada + (atr * 1.2)
        return entrada, salida_1, salida_2, stop_loss

def confirmar_15m_futuros(exchange, symbol, direccion):
    try:
        ohlcv_15m = obtener_velas_seguro(exchange, symbol, timeframe="15m", limit=220)
        if not ohlcv_15m or len(ohlcv_15m) < 205:
            return True
        df_15m = pd.DataFrame(ohlcv_15m, columns=["timestamp", "open", "high", "low", "close", "volume"])
        df_15m = calcular_indicadores(df_15m)
        vr = df_15m.iloc[-2]
        prev_r = df_15m.iloc[-3]
        if direccion == "LONG":
            return vr["close"] > vr["ema10"] or vr["sqz_val"] > prev_r["sqz_val"]
        else:
            return vr["close"] < vr["ema10"] or vr["sqz_val"] < prev_r["sqz_val"]
    except Exception:
        return True

def crear_exchange_futuros():
    ex = ccxt.bingx({
        "enableRateLimit": True,
        "options": {"defaultType": "swap"},
    })
    ex.load_markets()
    return ex

def obtener_top_pares_futuros(exchange):
    tickers = exchange.fetch_tickers()
    pares_volumen = []
    pares_ganadoras = []

    prefijos_excluir = ("NCSK", "NCCO", "NCFX", "NCID", "NCMT", "NCET")
    no_cripto = {
        "NASDAQ", "NDX", "US100", "SP500", "SPX", "US500", "US30", "DJI", "DOW",
        "DAX", "GER40", "UK100", "JP225", "HK50", "CN50", "VIX", "DXY",
        "XAU", "GOLD", "XAG", "SILVER", "OIL", "USOIL", "UKOIL", "WTI", "BRENT", "NGAS", "COPPER",
        "EUR", "GBP", "JPY", "AUD", "NZD", "CAD", "CHF", "MXN", "BRL", "TRY", "ZAR", "CNH",
        "AAPL", "TSLA", "NVDA", "MSFT", "AMZN", "GOOGL", "GOOG", "META", "NFLX", "AMD", "INTC",
        "COIN", "MSTR", "BABA", "NIO", "SPY", "QQQ", "IWM", "GLD", "SLV"
    }

    for symbol, data in tickers.items():
        if not symbol.endswith("/USDT:USDT"):
            continue
        if symbol.startswith(prefijos_excluir):
            continue

        base = symbol.split("/")[0].upper()
        if base in no_cripto or any(base.startswith(p) for p in prefijos_excluir):
            continue

        # Verificar en la metadata de BingX que sea contrato perpetuo estándar de cripto
        mercado = exchange.markets.get(symbol, {})
        info_raw = str(mercado.get("info", "")).upper()
        if any(tag in info_raw for tag in ("STOCK", "INDEX", "FOREX", "COMMODITY", "ETF", "TRADFI")):
            continue

        vol = data.get("quoteVolume")
        if not vol or float(vol) < 100000:
            continue

        pares_volumen.append((symbol, float(vol)))
        pct = data.get("percentage")
        if pct is not None:
            pares_ganadoras.append((symbol, abs(float(pct))))

    pares_volumen.sort(key=lambda item: item[1], reverse=True)
    lista_final = [p[0] for p in pares_volumen[:150]]

    pares_ganadoras.sort(key=lambda item: item[1], reverse=True)
    for sym, _ in pares_ganadoras[:30]:
        if sym not in lista_final:
            lista_final.append(sym)

    for moneda in MIS_MONEDAS:
        simbolo_obj = f"{moneda}/USDT:USDT"
        if simbolo_obj in tickers and simbolo_obj not in lista_final:
            lista_final.append(simbolo_obj)

    return lista_final


def escanear_bingx_futuros_1h():
    print("Iniciando escaneo BINGX FUTUROS (1h)...")
    try:
        ex_fut = crear_exchange_futuros()
        top_fut = obtener_top_pares_futuros(ex_fut)
    except Exception as e:
        print(f"Error conectando a BingX Futuros: {e}")
        return

    historial = cargar_historial()
    alertas_enviadas = 0

    for symbol in top_fut:
        try:
            ohlcv = obtener_velas_seguro(ex_fut, symbol, timeframe="1h", limit=230)
            if not ohlcv or len(ohlcv) < 210:
                continue

            df = pd.DataFrame(ohlcv, columns=["timestamp", "open", "high", "low", "close", "volume"])
            df = calcular_indicadores(df)

            direccion, tipo = evaluar_senales_futuros_1h(df)
            if not direccion:
                time.sleep(0.25)
                continue

            if not confirmar_15m_futuros(ex_fut, symbol, direccion):
                time.sleep(0.25)
                continue

            par_limpio = symbol.replace(":USDT", "")
            clave = f"BINGX_FUTUROS_1h_{par_limpio}_{direccion}_{tipo}"

            if not ya_alertado(historial, clave, 60):
                entrada, salida_1, _, stop_loss = calcular_niveles_futuros(df, direccion, tipo)
                ahora_arg = datetime.now(TZ_ARG).strftime("%d/%m/%Y · %H:%M h")
                icono = "🟢" if direccion == "LONG" else "🔴"

                msg = (
                    f"▪️ <b>ACTIVACIÓN DEL INDICADOR</b>\n"
                    f"FUTUROS · {direccion}\n\n"
                    f"{ahora_arg}\n\n"
                    f"{icono} <b>Activo:</b> {par_limpio}\n\n"
                    f"<b>Temporalidad:</b> 1 Hora (Tiempo estimado de la operación: 4 a 12 horas)\n"
                    f"────────────────────\n\n"
                    f"<b>Precio de entrada sugerido:</b> {formatear_precio(entrada)}\n\n"
                    f"<b>Precio de salida aproximada:</b> {formatear_precio(salida_1)}\n\n"
                    f"<b>Precio de Stop Loss:</b> {formatear_precio(stop_loss)}\n"
                    f"────────────────────"
                )
                enviar_telegram(msg)
                historial[clave] = datetime.now(timezone.utc).isoformat()
                alertas_enviadas += 1
                print(f"[BINGX FUTUROS 1H] Alerta {direccion} ({tipo}) enviada: {par_limpio}")

            time.sleep(0.25)
        except Exception as e:
            print(f"[BINGX FUTUROS 1H] Error analizando {symbol}: {e}")

    guardar_historial(historial)
    print(f"[BINGX FUTUROS 1H] Escaneo finalizado. Alertas enviadas: {alertas_enviadas}")

if __name__ == "__main__":
    try:
        ex = crear_exchange()
        generar_informe_btc(ex)
        lista_top150 = obtener_top_pares(ex)
        escanear_bingx_spot(ex, lista_top150, "4h")
        escanear_bingx_spot(ex, lista_top150, "1d")
        escanear_bingx_futuros_1h()
    except Exception as e:
        print(f"Error general en la ejecución: {e}")
        enviar_telegram(f"⚠️ <b>Error de conexión con BingX:</b> {e}")



