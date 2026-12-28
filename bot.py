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
            if "109415" in str(e):
                raise e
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
    rs = gain / loss.replace(0, np.nan)
    df["rsi"] = (100 - (100 / (1 + rs))).fillna(100)

    df["atr"] = tr.ewm(alpha=1 / 14, adjust=False).mean()
    up_move = df["high"] - df["high"].shift(1)
    down_move = df["low"].shift(1) - df["low"]
    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)

    plus_di = 100 * (pd.Series(plus_dm, index=df.index).ewm(alpha=1 / 14, adjust=False).mean() / df["atr"])
    minus_di = 100 * (pd.Series(minus_dm, index=df.index).ewm(alpha=1 / 14, adjust=False).mean() / df["atr"])
    df["plus_di"] = plus_di
    df["minus_di"] = minus_di
    dx = (abs(plus_di - minus_di) / (plus_di + minus_di).replace(0, np.nan)) * 100
    df["adx"] = dx.ewm(alpha=1 / 14, adjust=False).mean()

    df["vol_sma"] = df["volume"].rolling(window=20).mean().replace(0, np.nan)
    df["rvol"] = df["volume"] / df["vol_sma"]

    tp = (df["high"] + df["low"] + df["close"]) / 3
    vol_sum = df["volume"].rolling(window=20).sum().replace(0, np.nan)
    df["vwap20"] = (tp * df["volume"]).rolling(window=20).sum() / vol_sum

    return df


def evaluar_senales_spot(df, timeframe="4h"):
    v = df.iloc[-2]
    prev = df.iloc[-3]
    prev2 = df.iloc[-4]
    precio = v["close"]

    atr_pct_max = 0.055 if timeframe == "4h" else 0.09
    if (v["atr"] / precio) > atr_pct_max:
        return None

    velas_7d = 42 if timeframe == "4h" else 7
    subida_7d_max = 0.25 if timeframe == "4h" else 0.35
    base_7d = float(df["close"].iloc[-2 - velas_7d])
    sin_pump_7d = ((precio - base_7d) / base_7d) <= subida_7d_max if base_7d > 0 else True

    adx_ok = v["adx"] > 18
    vol_ok = v["rvol"] >= 0.85
    di_alcista = v["plus_di"] > v["minus_di"]
    sobre_vwap = precio >= v["vwap20"]

    rango_vela = max(v["high"] - v["low"], 1e-12)
    cierre_fuerte = (v["close"] - v["low"]) / rango_vela >= 0.55
    mult_atr = 1.8 if timeframe == "4h" else 2.0
    no_extendida = (precio - v["ema10"]) <= (mult_atr * v["atr"])

    # 1. Tendencia Alcista
    emas_bull = precio > v["ema200"] and v["ema10"] > v["ema30"] > v["ema55"]
    sqz_bull = (
        v["sqz_val"] > 0
        and v["sqz_val"] > prev["sqz_val"]
        and (prev["sqz_on"] or prev["sqz_val"] <= 0 or prev2["sqz_val"] <= 0)
    )
    rsi_bull = 45 <= v["rsi"] <= 72
    if (
        emas_bull
        and sqz_bull
        and adx_ok
        and di_alcista
        and vol_ok
        and rsi_bull
        and sobre_vwap
        and cierre_fuerte
        and no_extendida
        and sin_pump_7d
    ):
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
    if (
        tendencia_fondo
        and retroceso_ema10
        and inicio_valle_verde
        and (adx_fuerte_subiendo or adx_tomando_fuerza)
        and di_alcista
        and vol_ok
        and sobre_vwap
        and cierre_fuerte
        and no_extendida
        and sin_pump_7d
    ):
        return "PULLBACK_EMA10"

    # 3. Rebote en Tendencia Bajista
    contexto_bajista = precio < v["ema55"] and v["ema55"] < v["ema200"]
    altos_mas_altos = v["high"] > prev["high"] and prev["high"] > prev2["high"]
    sube_a_ema10 = precio > v["ema10"] and (prev["close"] <= prev["ema10"] or prev2["close"] <= prev2["ema10"])
    valle_verde_activo = v["sqz_val"] > 0 and v["sqz_val"] > prev["sqz_val"]
    adx_sin_fuerza = v["adx"] < 23 or v["adx"] < prev["adx"]
    if contexto_bajista and altos_mas_altos and sube_a_ema10 and valle_verde_activo and adx_sin_fuerza and vol_ok and cierre_fuerte:
        return "REBOTE_BAJISTA"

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
        stop_loss = max(min(entrada - (atr * 1.4), v["ema30"] * 0.995), entrada - (atr * 2.2))

    else:
        salida_1 = entrada + (atr * 2.0)
        salida_2 = entrada + (atr * 3.8)
        stop_loss = max(min(entrada - (atr * 1.5), v["ema30"] * 0.995), entrada - (atr * 2.2))

    if stop_loss >= entrada:
        stop_loss = entrada - (atr * 1.0)
    if salida_1 <= entrada:
        salida_1 = entrada + (atr * 1.2)
    if salida_2 <= salida_1:
        salida_2 = salida_1 + (atr * 1.2)

    return entrada, salida_1, salida_2, stop_loss


def confirmar_marco_menor(exchange, symbol, timeframe_principal, senal=None):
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

    if senal == "REBOTE_BAJISTA":
        return True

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
    precio_btc = 0.0
    try:
        ticker_btc = exchange.fetch_ticker("BTC/USDT")
        if ticker_btc and ticker_btc.get("last"):
            precio_btc = float(ticker_btc["last"])
    except Exception:
        pass

    resumen_tfs = []
    for tf, nombre_tf in [("4h", "4H"), ("1d", "Diario")]:
        tendencia = "Neutral"
        estado_entrada = "Sin entrada"
        try:
            ohlcv = obtener_velas_seguro(exchange, "BTC/USDT", timeframe=tf, limit=230)
            if ohlcv and len(ohlcv) >= 205:
                df = pd.DataFrame(ohlcv, columns=["timestamp", "open", "high", "low", "close", "volume"])
                df = calcular_indicadores(df)
                v = df.iloc[-2]
                if precio_btc == 0:
                    precio_btc = float(v["close"])

                if v["close"] > v["ema55"] and v["close"] > v["ema200"]:
                    tendencia = "Alcista"
                elif v["close"] < v["ema55"] and v["close"] < v["ema200"]:
                    tendencia = "Bajista"
                else:
                    tendencia = "Rango"

                if evaluar_senales_spot(df, timeframe=tf):
                    estado_entrada = "Con entrada"
        except Exception as e:
            print(f"Error leyendo contexto BTC {tf}: {e}")

        resumen_tfs.append(f"• <b>{nombre_tf}:</b> {tendencia} | {estado_entrada}")

    ahora_arg = datetime.now(TZ_ARG).strftime("%d/%m · %H:%M h")
    msg_btc = (
        f"₿ <b>BITCOIN</b> ({ahora_arg})\n"
        f"💵 <b>Precio actual:</b> {formatear_precio(precio_btc)}\n"
        + "\n".join(resumen_tfs)
    )
    enviar_telegram(msg_btc)


MIS_MONEDAS = ["BTC", "ETH", "NEO", "ADA", "DOT", "XRP", "SOL", "OPENEDEN", "LINK", "PAXG", "XAUT"]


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
    prefijos_excluir = ("NCSK", "NCCO", "NCFX", "NCID", "NCMT", "NCET")
    monedas_estables = ("USDC/USDT", "FDUSD/USDT", "TUSD/USDT", "USDP/USDT", "BUSD/USDT", "DAI/USDT", "EUR/USDT")
    no_cripto = {
        "NASDAQ", "NDX", "US100", "SP500", "SPX", "US500", "US30", "DJI", "DOW",
        "DAX", "GER40", "UK100", "JP225", "HK50", "CN50", "VIX", "DXY",
        "XAU", "GOLD", "XAG", "SILVER", "OIL", "USOIL", "UKOIL", "WTI", "BRENT", "NGAS", "COPPER",
        "EUR", "GBP", "JPY", "AUD", "NZD", "CAD", "CHF", "MXN", "BRL", "TRY", "ZAR", "CNH",
        "AAPL", "TSLA", "NVDA", "MSFT", "AMZN", "GOOGL", "GOOG", "META", "NFLX", "AMD", "INTC",
        "COIN", "MSTR", "BABA", "NIO", "SPY", "QQQ", "IWM", "GLD", "SLV"
    }

    for symbol, data in tickers.items():
        if not symbol.endswith("/USDT") or ":" in symbol:
            continue
        if symbol.startswith(prefijos_excluir) or symbol.startswith(monedas_estables):
            continue
        base = symbol.split("/")[0].upper()
        if base in no_cripto or any(base.startswith(p) for p in prefijos_excluir):
            continue
        vol = data.get("quoteVolume")
        if not vol or float(vol) < 100000:
            continue
        pares_volumen.append((symbol, float(vol)))
        pct = data.get("percentage")
        if pct is not None and float(pct) > 0:
            pares_ganadoras.append((symbol, float(pct)))

    pares_volumen.sort(key=lambda item: item[1], reverse=True)
    lista_final = [p[0] for p in pares_volumen[:150]]

    pares_ganadoras.sort(key=lambda item: item[1], reverse=True)
    for sym, _ in pares_ganadoras[:30]:
        if sym not in lista_final:
            lista_final.append(sym)

    for moneda in MIS_MONEDAS:
        simbolo_obj = f"{moneda}/USDT"
        if simbolo_obj in tickers and simbolo_obj not in lista_final:
            lista_final.append(simbolo_obj)

    return lista_final


OPERACIONES_FILE = "operaciones_activas.json"

def cargar_operaciones():
    if os.path.exists(OPERACIONES_FILE):
        try:
            with open(OPERACIONES_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return []
    return []

def guardar_operaciones(ops):
    with open(OPERACIONES_FILE, "w", encoding="utf-8") as f:
        json.dump(ops, f, indent=2)

def registrar_operacion(symbol, timeframe, senal, entrada, salida, recompra, tipo_mercado="SPOT", nombre_mostrar=None):
    ops = cargar_operaciones()
    for op in ops:
        if op["symbol"] == symbol and op["timeframe"] == timeframe:
            return

    horas_duracion = 72 if timeframe == "4h" else 240
    etiqueta_tf = "4H" if timeframe == "4h" else "Diaria"

    ops.append({
        "symbol": symbol,
        "nombre_mostrar": nombre_mostrar or symbol,
        "timeframe": timeframe,
        "etiqueta_tf": etiqueta_tf,
        "senal": senal,
        "entrada": float(entrada),
        "salida": float(salida),
        "recompra": float(recompra),
        "tipo_mercado": tipo_mercado,
        "fecha_inicio": datetime.now(timezone.utc).isoformat(),
        "horas_duracion": horas_duracion,
    })
    guardar_operaciones(ops)

def revisar_seguimiento_operaciones(ex_spot):
    ops = cargar_operaciones()
    if not ops:
        return

    ahora_utc = datetime.now(timezone.utc)
    ahora_arg = datetime.now(TZ_ARG).strftime("%d/%m · %H:%M h")
    lineas_resumen = []
    ops_restantes = []

    ex_swap = None
    if any(op.get("tipo_mercado") in ("COMMODITIES", "ACCIONES") for op in ops):
        try:
            ex_swap = ccxt.bingx({"enableRateLimit": True, "options": {"defaultType": "swap"}})
            ex_swap.load_markets()
        except Exception:
            pass

    for op in ops:
        symbol = op["symbol"]
        nombre_mostrar = op.get("nombre_mostrar", symbol)
        tf = op["timeframe"]
        etiqueta_tf = op.get("etiqueta_tf", tf.upper())
        entrada = op["entrada"]
        salida = op["salida"]
        recompra = op["recompra"]
        fecha_inicio = datetime.fromisoformat(op["fecha_inicio"])
        horas_duracion = op["horas_duracion"]
        tipo_mercado = op.get("tipo_mercado", "SPOT")

        ex_usar = ex_swap if (tipo_mercado in ("COMMODITIES", "ACCIONES") and ex_swap) else ex_spot
        if not ex_usar:
            ops_restantes.append(op)
            continue

        try:
            ohlcv = obtener_velas_seguro(ex_usar, symbol, timeframe=tf, limit=220)
            if not ohlcv or len(ohlcv) < 60:
                ops_restantes.append(op)
                continue

            df = pd.DataFrame(ohlcv, columns=["timestamp", "open", "high", "low", "close", "volume"])
            df = calcular_indicadores(df)
            precio_actual = float(df["close"].iloc[-1])
            vela_cerrada = df.iloc[-2]
            prev_vela = df.iloc[-3]

            pct = ((precio_actual - entrada) / entrada) * 100
            signo = "+" if pct >= 0 else ""
            pct_txt = f"{signo}{pct:.1f}%".replace(".", ",")

            horas_transcurridas = (ahora_utc - fecha_inicio).total_seconds() / 3600.0
            horas_restantes = max(0, horas_duracion - horas_transcurridas)

            if precio_actual >= salida or df["high"].iloc[-2] >= salida:
                lineas_resumen.append(
                    f"• <b>{nombre_mostrar}</b> ({etiqueta_tf}): {pct_txt} | 🎯 Objetivo alcanzado (Cerrada)"
                )
                continue

            if horas_transcurridas >= horas_duracion:
                plazo_lbl = "3d" if horas_duracion == 72 else "10d"
                lineas_resumen.append(
                    f"• <b>{nombre_mostrar}</b> ({etiqueta_tf}): {pct_txt} | ⏱️ Plazo {plazo_lbl} cumplido (Cerrada)"
                )
                continue

            perdio_ema30 = vela_cerrada["close"] < vela_cerrada["ema30"] and vela_cerrada["close"] < vela_cerrada["ema10"]
            sqz_rojo_fuerte = vela_cerrada["sqz_val"] < 0 and vela_cerrada["sqz_val"] < prev_vela["sqz_val"]
            rsi_debil = vela_cerrada["rsi"] < 42

            if (perdio_ema30 and sqz_rojo_fuerte) or (perdio_ema30 and rsi_debil):
                lineas_resumen.append(
                    f"• <b>{nombre_mostrar}</b> ({etiqueta_tf}): {pct_txt} | ⚠️ Perdió fuerza -> Sugerencia: salir antes"
                )
                continue

            if precio_actual <= recompra:
                lineas_resumen.append(
                    f"• <b>{nombre_mostrar}</b> ({etiqueta_tf}): {pct_txt} | 🔄 En zona de recompra ({formatear_precio(recompra)})"
                )
                ops_restantes.append(op)
                continue

            if horas_restantes >= 24:
                tiempo_rest_txt = f"Quedan {int(round(horas_restantes / 24))}d"
            else:
                tiempo_rest_txt = f"Quedan {int(max(1, round(horas_restantes)))}h"

            lineas_resumen.append(
                f"• <b>{nombre_mostrar}</b> ({etiqueta_tf}): {pct_txt} | 🟢 Sigue en curso ({tiempo_rest_txt})"
            )
            ops_restantes.append(op)
            time.sleep(0.2)
        except Exception as e:
            print(f"Error revisando seguimiento de {symbol}: {e}")
            ops_restantes.append(op)

    guardar_operaciones(ops_restantes)

    if lineas_resumen:
        msg_seg = (
            f"📋 <b>SEGUIMIENTO DE POSIBLES COMPRAS</b> ({ahora_arg})\n\n"
            + "\n".join(lineas_resumen)
        )
        enviar_telegram(msg_seg)
        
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

            if not confirmar_marco_menor(exchange, symbol, timeframe, senal):
                time.sleep(0.25)
                continue

            clave = f"BINGX_SPOT_{timeframe}_{symbol}_{senal}"
            if not ya_alertado(historial, clave, cooldown_min):
                entrada, salida_1, _, stop_loss = calcular_niveles_operacion(df, senal)
                ahora_arg = datetime.now(TZ_ARG).strftime("%d/%m/%Y · %H:%M h")
                texto_temp = (
                    "4 Horas (Tiempo estimado de la operación: 1 a 3 días)"
                    if timeframe == "4h"
                    else "Diaria (Tiempo estimado de la operación: 7 a 10 días)"
                )

                msg = (
                    f"▪️ <b>ACTIVACIÓN DEL INDICADOR</b>\n"
                    f"SPOT\n"
                    f"{ahora_arg}\n"
                    f"🟢 <b>Activo:</b> {symbol}\n"
                    f"<b>Temporalidad:</b> {texto_temp}\n"
                    f"────────────────────\n"
                    f"<b>Precio de entrada sugerido:</b> {formatear_precio(entrada)}\n"
                    f"<b>Precio de salida aproximada:</b> {formatear_precio(salida_1)}\n"
                    f"<b>Precio de recompra aproximada:</b> {formatear_precio(stop_loss)}\n"
                    f"────────────────────"
                )
                enviar_telegram(msg)
                registrar_operacion(symbol, timeframe, senal, entrada, salida_1, stop_loss, tipo_mercado="SPOT")
                historial[clave] = datetime.now(timezone.utc).isoformat()
                guardar_historial(historial)
                alertas_enviadas += 1
                print(f"[BINGX SPOT] Alerta {senal} enviada: {symbol} ({timeframe})")

            time.sleep(0.25)
        except Exception as e:
            print(f"[BINGX SPOT] Error analizando {symbol}: {e}")

    guardar_historial(historial)
    print(f"[BINGX SPOT] Escaneo ({timeframe}) finalizado. Alertas enviadas: {alertas_enviadas}")
    return alertas_enviadas

def escanear_tradfi_bingx(timeframe):
    """Escanea Commodities (Oro, Plata, Petróleo) y las Top 50 Acciones más operadas en BingX."""
    cooldown_map = {"4h": 240, "1d": 1440}
    cooldown_min = cooldown_map.get(timeframe, 240)
    historial = cargar_historial()
    alertas_enviadas = 0

    try:
        ex_swap = ccxt.bingx({
            "enableRateLimit": True,
            "options": {"defaultType": "swap"},
        })
        markets = ex_swap.load_markets()
        tickers = ex_swap.fetch_tickers()
    except Exception as e:
        print(f"Error cargando TradFi BingX: {e}")
        return 0

    objetivos = []
    vistos = set()
    acciones_con_vol = []

    for sym in markets:
        s_up = sym.upper()
        if not s_up.endswith(":USDT"):
            continue
        base = s_up.split("/")[0]

        if ("GOLD" in base or "XAU" in base) and "ORO" not in vistos:
            objetivos.append(("COMMODITIES", "ORO", sym))
            vistos.add("ORO")
        elif ("SILVER" in base or "XAG" in base) and "PLATA" not in vistos:
            objetivos.append(("COMMODITIES", "PLATA", sym))
            vistos.add("PLATA")
        elif ("WTI" in base or "USOIL" in base or "OILWTI" in base) and "PETRÓLEO WTI" not in vistos:
            objetivos.append(("COMMODITIES", "PETRÓLEO WTI", sym))
            vistos.add("PETRÓLEO WTI")
        elif ("BRENT" in base or "UKOIL" in base) and "PETRÓLEO BRENT" not in vistos:
            objetivos.append(("COMMODITIES", "PETRÓLEO BRENT", sym))
            vistos.add("PETRÓLEO BRENT")
        elif base.startswith("NCSK"):
            nombre_acc = base.replace("NCSK", "").replace("2USD", "").replace("USD", "")
            vol = float(tickers.get(sym, {}).get("quoteVolume") or 0)
            if nombre_acc and vol > 0:
                acciones_con_vol.append((vol, nombre_acc, sym))

    acciones_con_vol.sort(key=lambda item: item[0], reverse=True)
    for _, nombre_acc, sym in acciones_con_vol[:50]:
        if nombre_acc not in vistos:
            objetivos.append(("ACCIONES", nombre_acc, sym))
            vistos.add(nombre_acc)

    for tipo_mercado, nombre_limpio, symbol in objetivos:
        try:
            ohlcv = obtener_velas_seguro(ex_swap, symbol, timeframe=timeframe, limit=230)
            if not ohlcv or len(ohlcv) < 210:
                continue

            df = pd.DataFrame(ohlcv, columns=["timestamp", "open", "high", "low", "close", "volume"])
            df = calcular_indicadores(df)

            senal = evaluar_senales_spot(df, timeframe=timeframe)
            if not senal:
                time.sleep(0.25)
                continue

            if not confirmar_marco_menor(ex_swap, symbol, timeframe, senal):
                time.sleep(0.25)
                continue

            clave = f"BINGX_{tipo_mercado}_{timeframe}_{nombre_limpio}_{senal}"
            if not ya_alertado(historial, clave, cooldown_min):
                entrada, salida_1, _, stop_loss = calcular_niveles_operacion(df, senal)
                ahora_arg = datetime.now(TZ_ARG).strftime("%d/%m/%Y · %H:%M h")
                texto_temp = (
                    "4 Horas (Tiempo estimado de la operación: 1 a 3 días)"
                    if timeframe == "4h"
                    else "Diaria (Tiempo estimado de la operación: 7 a 10 días)"
                )

                msg = (
                    f"▪️ <b>ACTIVACIÓN DEL INDICADOR</b>\n"
                    f"{tipo_mercado}\n"
                    f"{ahora_arg}\n"
                    f"🟢 <b>Activo:</b> {nombre_limpio}\n"
                    f"<b>Temporalidad:</b> {texto_temp}\n"
                    f"────────────────────\n"
                    f"<b>Precio de entrada sugerido:</b> {formatear_precio(entrada)}\n"
                    f"<b>Precio de salida aproximada:</b> {formatear_precio(salida_1)}\n"
                    f"<b>Precio de recompra aproximada:</b> {formatear_precio(stop_loss)}\n"
                    f"────────────────────"
                )
                enviar_telegram(msg)
                registrar_operacion(
                    symbol, timeframe, senal, entrada, salida_1, stop_loss,
                    tipo_mercado=tipo_mercado, nombre_mostrar=nombre_limpio
                )
                historial[clave] = datetime.now(timezone.utc).isoformat()
                guardar_historial(historial)
                alertas_enviadas += 1

            time.sleep(0.25)
        except Exception as e:
            if "109415" not in str(e):
                print(f"[BINGX {tipo_mercado}] Error analizando {nombre_limpio}: {e}")

    guardar_historial(historial)
    return alertas_enviadas
    
def verificar_y_enviar_reporte_diario(exchange, ex_swap=None):
    ahora_arg = datetime.now(TZ_ARG)
    fecha_hoy = ahora_arg.strftime("%Y-%m-%d")
    if not (ahora_arg.hour == 22 and ahora_arg.minute >= 25):
        return

    historial = cargar_historial()
    if historial.get("ultimo_reporte_diario") == fecha_hoy:
        return

    hace_24h = datetime.now(timezone.utc).timestamp() - 86400
    c_4h = 0
    c_1d = 0
    c_tend = 0
    c_pull = 0
    c_rebote = 0

    for clave, fecha_iso in historial.items():
        if not clave.startswith("BINGX_") or not isinstance(fecha_iso, str):
            continue
        try:
            ts = datetime.fromisoformat(fecha_iso).timestamp()
        except Exception:
            continue
        if ts < hace_24h:
            continue
        if "_4h_" in clave:
            c_4h += 1
        elif "_1d_" in clave:
            c_1d += 1
        if clave.endswith("_TENDENCIA"):
            c_tend += 1
        elif clave.endswith("_PULLBACK_EMA10"):
            c_pull += 1
        elif clave.endswith("_REBOTE_BAJISTA"):
            c_rebote += 1

    ops = []
    if os.path.exists("operaciones_activas.json"):
        try:
            with open("operaciones_activas.json", "r", encoding="utf-8") as f:
                ops = json.load(f)
        except Exception:
            ops = []

    total_24h = c_4h + c_1d
    if total_24h == 0 and not ops:
        historial["ultimo_reporte_diario"] = fecha_hoy
        guardar_historial(historial)
        return

    tp_cnt = 0
    bien_cnt = 0
    recompra_cnt = 0
    curso_cnt = 0
    curso_pos = 0
    dist_recompra = []
    mejor_nombre = "s/d"
    mejor_tf = ""
    mejor_pct = -999.0

    for op in ops:
        entrada = float(op.get("entrada") or 0)
        salida = float(op.get("salida") or 0)
        recompra = float(op.get("recompra") or 0)
        if entrada <= 0:
            continue

        if recompra > 0:
            dist_recompra.append(((recompra - entrada) / entrada) * 100)

        ex_uso = exchange if op.get("tipo_mercado") == "SPOT" else ex_swap
        if ex_uso is None:
            continue

        tf = op.get("timeframe", "4h")
        try:
            velas = obtener_velas_seguro(ex_uso, op["symbol"], timeframe=tf, limit=60)
            inicio_ms = int(datetime.fromisoformat(op["fecha_inicio"]).timestamp() * 1000)
            posteriores = [v for v in velas if v[0] >= inicio_ms]
            if not posteriores:
                curso_cnt += 1
                continue

            max_high = max(float(v[2]) for v in posteriores)
            min_low = min(float(v[3]) for v in posteriores)
            ultimo_close = float(posteriores[-1][4])
            max_favor = ((max_high - entrada) / entrada) * 100

            if max_favor > mejor_pct:
                mejor_pct = max_favor
                mejor_nombre = op.get("nombre_mostrar", op["symbol"])
                mejor_tf = op.get("etiqueta_tf", tf.upper())

            if salida > 0 and max_high >= salida:
                tp_cnt += 1
            elif recompra > 0 and min_low <= recompra:
                recompra_cnt += 1
            elif max_favor >= 1.5:
                bien_cnt += 1
            else:
                curso_cnt += 1
                if ultimo_close > entrada:
                    curso_pos += 1
        except Exception:
            curso_cnt += 1

    eval_total = tp_cnt + bien_cnt + recompra_cnt + curso_cnt
    efectividad = ((tp_cnt + bien_cnt + curso_pos) / eval_total) * 100 if eval_total else 0.0
    prom_rec = f"{sum(dist_recompra) / len(dist_recompra):.1f}%" if dist_recompra else "s/d"
    linea_mejor = (
        f"{mejor_nombre} ({mejor_tf}) +{mejor_pct:.2f}%"
        if mejor_pct > -999.0
        else "s/d"
    )

    msg = (
        f"📊 <b>RESUMEN ESTADÍSTICO DIARIO ({fecha_hoy})</b>\n"
        f"🕒 Cierre de jornada (22:30 hs)\n\n"
        f"📌 <b>Señales emitidas (24h):</b> {total_24h}\n"
        f"• Spot/TradFi 4H: {c_4h} | Diaria: {c_1d}\n"
        f"• Tendencia: {c_tend} | Pullback EMA10: {c_pull} | Rebote: {c_rebote}\n\n"
        f"🎯 <b>Comportamiento real ({eval_total} en seguimiento):</b>\n"
        f"✅ Salida aproximada alcanzada: <b>{tp_cnt}</b>\n"
        f"🟢 Arrancó bien (≥1,5% a favor): <b>{bien_cnt}</b>\n"
        f"🔄 Tocó zona de recompra: <b>{recompra_cnt}</b>\n"
        f"⏳ En curso recientes: <b>{curso_cnt}</b> ({curso_pos} en positivo)\n\n"
        f"📈 <b>Efectividad direccional real:</b> {efectividad:.1f}%\n"
        f"🛡️ <b>Recompra promedio:</b> {prom_rec}\n"
        f"🏆 <b>Mejor avance:</b> {linea_mejor}"
    )

    enviar_telegram(msg)
    historial["ultimo_reporte_diario"] = fecha_hoy
    guardar_historial(historial)

if __name__ == "__main__":
    try:
        ex = crear_exchange()
        revisar_seguimiento_operaciones(ex)
        lista_top150 = obtener_top_pares(ex)
        total_4h = escanear_bingx_spot(ex, lista_top150, "4h")
        total_1d = escanear_bingx_spot(ex, lista_top150, "1d")
        tradfi_4h = escanear_tradfi_bingx("4h")
        tradfi_1d = escanear_tradfi_bingx("1d")

        if (total_4h + total_1d + tradfi_4h + tradfi_1d) > 0:
            generar_informe_btc(ex)

        try:
            ex_swap_rep = ccxt.bingx({
                "enableRateLimit": True,
                "options": {"defaultType": "swap"},
            })
        except Exception:
            ex_swap_rep = None
        verificar_y_enviar_reporte_diario(ex, ex_swap_rep)
    except Exception as e:
        print(f"Error general en la ejecución: {e}")

