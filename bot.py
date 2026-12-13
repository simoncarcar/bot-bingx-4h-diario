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


def enviar_telegram(mensaje):
    if not TELEGRAM_TOKEN or not TELEGRAM_CHAT_ID:
        print("Faltan configurar TELEGRAM_TOKEN o TELEGRAM_CHAT_ID")
        return
    url = "https://" + "api." + chr(47) + "bot" + str(TELEGRAM_TOKEN) + "/sendMessage"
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


def analizar_smc_luxalgo(df):
    sub = df.iloc[:-1].tail(60).reset_index(drop=True)
    precio_actual = sub["close"].iloc[-1]

    swing_highs = []
    swing_lows = []
    for i in range(3, len(sub) - 3):
        h = sub["high"].iloc[i]
        l = sub["low"].iloc[i]
        if h == sub["high"].iloc[i - 3 : i + 4].max():
            swing_highs.append((i, h))
        if l == sub["low"].iloc[i - 3 : i + 4].min():
            swing_lows.append((i, l))

    estructura = "Rango / Consolidación"
    tendencia_previa = "neutral"

    if len(swing_highs) >= 2 and len(swing_lows) >= 2:
        prev_sh = swing_highs[-2][1]
        last_sh = swing_highs[-1][1]
        prev_sl = swing_lows[-2][1]
        last_sl = swing_lows[-1][1]

        if last_sh > prev_sh and last_sl > prev_sl:
            tendencia_previa = "bull"
        elif last_sh < prev_sh and last_sl < prev_sl:
            tendencia_previa = "bear"

        if precio_actual > last_sh:
            estructura = "BOS Alcista (Continuación)" if tendencia_previa == "bull" else "CHoCH Alcista (Cambio de Carácter)"
        elif precio_actual < last_sl:
            estructura = "BOS Bajista (Continuación)" if tendencia_previa == "bear" else "CHoCH Bajista (Cambio de Carácter)"
        else:
            estructura = "Estructura Alcista (HL/HH)" if tendencia_previa == "bull" else (
                "Estructura Bajista (LH/LL)" if tendencia_previa == "bear" else "En Rango Interno"
            )

    fvg_texto = "Sin FVG cercano activo"
    for i in range(len(sub) - 2, max(2, len(sub) - 25), -1):
        if sub["low"].iloc[i] > sub["high"].iloc[i - 2]:
            fvg_top = sub["low"].iloc[i]
            fvg_bot = sub["high"].iloc[i - 2]
            min_posterior = sub["low"].iloc[i + 1 :].min() if i + 1 < len(sub) else precio_actual
            if min_posterior > fvg_bot:
                fvg_texto = f"FVG Alcista (Soporte): {fvg_bot:.6g} - {fvg_top:.6g}"
                break
        if sub["high"].iloc[i] < sub["low"].iloc[i - 2]:
            fvg_bot = sub["high"].iloc[i]
            fvg_top = sub["low"].iloc[i - 2]
            max_posterior = sub["high"].iloc[i + 1 :].max() if i + 1 < len(sub) else precio_actual
            if max_posterior < fvg_top:
                fvg_texto = f"FVG Bajista (Imán/Res): {fvg_bot:.6g} - {fvg_top:.6g}"
                break

    ob_texto = "Sin OB activo cercano"
    for i in range(len(sub) - 3, max(1, len(sub) - 35), -1):
        c_open = sub["open"].iloc[i]
        c_close = sub["close"].iloc[i]
        c_high = sub["high"].iloc[i]
        c_low = sub["low"].iloc[i]
        if c_close < c_open and sub["close"].iloc[i + 1] > c_high and sub["close"].iloc[i + 2] > c_high:
            if sub["low"].iloc[i + 1 :].min() >= c_low * 0.995:
                ob_texto = f"Bullish OB (Demanda): {c_low:.6g} - {c_high:.6g}"
                break
        if c_close > c_open and sub["close"].iloc[i + 1] < c_low and sub["close"].iloc[i + 2] < c_low:
            if sub["high"].iloc[i + 1 :].max() <= c_high * 1.005:
                ob_texto = f"Bearish OB (Oferta): {c_low:.6g} - {c_high:.6g}"
                break

    return {
        "estructura": estructura,
        "fvg": fvg_texto,
        "ob": ob_texto,
    }


def calcular_liquidaciones_leviathan(df):
    sub = df.iloc[:-1].tail(30)
    v = sub.iloc[-1]
    precio = v["close"]
    min_reciente = sub["low"].min()
    max_reciente = sub["high"].max()

    liq_long_100x = max_reciente * 0.99
    liq_long_50x = max_reciente * 0.98

    liq_short_100x = min_reciente * 1.01
    liq_short_50x = min_reciente * 1.02

    vwap = v["vwap20"] if not np.isnan(v["vwap20"]) else precio
    banda_inf_100x = vwap * 0.99
    banda_inf_50x = vwap * 0.98

    nota_spot = "Precio en zona neutral respecto a liquidaciones"
    if precio <= liq_long_50x * 1.005 or precio <= banda_inf_50x * 1.005:
        nota_spot = "✅ BARRIDA 50x/100x COMPLETADA (Zona óptima compra Spot)"
    elif precio <= liq_long_100x * 1.005 or precio <= banda_inf_100x * 1.005:
        nota_spot = "⚡ TOCANDO LIQ 100x LONGS (Posible mecha a zona 50x)"
    elif precio > max_reciente * 0.995:
        nota_spot = "⚠️ Cerca de máximos (Esperar retroceso a zona Liq 50x/100x)"

    return {
        "long_100x": liq_long_100x,
        "long_50x": liq_long_50x,
        "short_100x": liq_short_100x,
        "short_50x": liq_short_50x,
        "nota_spot": nota_spot,
    }
MIS_MONEDAS = ["BTC", "ETH", "NEO", "ADA", "DOT", "XRP", "SOL", "LINK"]


def crear_exchange():
    return ccxt.bingx({
        "enableRateLimit": True,
        "options": {"defaultType": "spot"},
    })


def obtener_top_pares(exchange):
    tickers = exchange.fetch_tickers()
    pares = []
    prefijos_excluir = ("NCSK", "NCCO", "NCFX", "NCID")
    monedas_estables = ("USDC/USDT", "FDUSD/USDT", "TUSD/USDT", "USDP/USDT", "BUSD/USDT", "DAI/USDT", "EUR/USDT")

    for symbol, data in tickers.items():
        if symbol.startswith(prefijos_excluir) or symbol.startswith(monedas_estables):
            continue
        vol = data.get("quoteVolume")
        if not vol:
            continue

        if symbol.endswith("/USDT") and ":" not in symbol:
            pares.append((symbol, float(vol)))

    pares.sort(key=lambda item: item[1], reverse=True)
    lista_final = [p[0] for p in pares[:100]]

    for moneda in MIS_MONEDAS:
        simbolo_obj = f"{moneda}/USDT"
        if simbolo_obj in tickers and simbolo_obj not in lista_final:
            lista_final.append(simbolo_obj)

    return lista_final


def escanear_bingx_spot(timeframe):
    etiqueta = "BINGX SPOT"
    cooldown_map = {"4h": 240, "1d": 1440}
    cooldown_min = cooldown_map.get(timeframe, 240)

    print(f"Iniciando escaneo {etiqueta} ({timeframe})...")
    try:
        exchange = crear_exchange()
        top100 = obtener_top_pares(exchange)
    except Exception as e:
        print(f"No se pudo conectar a {etiqueta} ({timeframe}): {e}")
        enviar_telegram(f"⚠️ <b>{etiqueta} ({timeframe.upper()}):</b> Sin acceso temporal desde el servidor.")
        return

    historial = cargar_historial()
    alertas_enviadas = 0

    for symbol in top100:
        try:
            ohlcv = obtener_velas_seguro(exchange, symbol, timeframe=timeframe, limit=230)
            if not ohlcv or len(ohlcv) < 210:
                continue

            df = pd.DataFrame(ohlcv, columns=["timestamp", "open", "high", "low", "close", "volume"])
            df = calcular_indicadores(df)

            v = df.iloc[-2]
            prev = df.iloc[-3]
            prev2 = df.iloc[-4]

            precio = v["close"]
            adx_ok = v["adx"] > 18
            vol_ok = v["rvol"] >= 1.0

            # --- 1. ESTRATEGIA ALCISTA DE TENDENCIA (COMPRA SPOT) ---
            emas_bull = precio > v["ema200"] and v["ema10"] > v["ema30"] > v["ema55"]
            sqz_bull = (
                v["sqz_val"] > 0
                and v["sqz_val"] > prev["sqz_val"]
                and (prev["sqz_on"] or prev["sqz_val"] <= 0 or prev2["sqz_val"] <= 0)
            )
            rsi_bull = 45 <= v["rsi"] <= 72

            # --- 2. ESTRATEGIA RETROCESO A EMA 10 EN TENDENCIA ALCISTA ---
            tendencia_fondo = precio > v["ema55"] and v["ema55"] > v["ema200"]
            retroceso_ema10 = (prev["low"] <= prev["ema10"] or prev["close"] < prev["ema10"]) and (precio > v["ema10"])
            inicio_valle_verde = (
                v["sqz_val"] > 0
                and v["sqz_val"] > prev["sqz_val"]
                and (prev["sqz_val"] <= 0 or prev["sqz_val"] <= prev2["sqz_val"])
            )
            adx_fuerte_subiendo = v["adx"] > 23 and v["adx"] > prev["adx"]
            adx_tomando_fuerza = v["adx"] <= 23 and v["adx"] > prev["adx"] and prev["adx"] > prev2["adx"]
            adx_pullback_ok = adx_fuerte_subiendo or adx_tomando_fuerza

            # --- 3. ESTRATEGIA REBOTE EN TENDENCIA BAJISTA (HH + SUBE A EMA10 + VALLE VERDE + ADX DÉBIL) ---
            contexto_bajista = precio < v["ema55"] and v["ema55"] < v["ema200"]
            altos_mas_altos = v["high"] > prev["high"] and prev["high"] > prev2["high"]
            sube_a_ema10 = precio > v["ema10"] and (prev["close"] <= prev["ema10"] or prev2["close"] <= prev2["ema10"])
            valle_verde_activo = v["sqz_val"] > 0 and v["sqz_val"] > prev["sqz_val"]
            adx_sin_fuerza = v["adx"] < 23 or v["adx"] < prev["adx"]

            if emas_bull and sqz_bull and adx_ok and vol_ok and rsi_bull:
                clave = f"BINGX_SPOT_{timeframe}_{symbol}_TENDENCIA"
                if not ya_alertado(historial, clave, cooldown_min):
                    smc = analizar_smc_luxalgo(df)
                    liq = calcular_liquidaciones_leviathan(df)
                    sl = precio - (v["atr"] * 1.5)
                    tp = precio + (v["atr"] * 3.0)
                    msg = (
                        f"🟢 <b>[{etiqueta}] TENDENCIA COMPRA ({timeframe.upper()})</b>\n"
                        f"🪙 <b>Par:</b> {symbol}\n"
                        f"💵 <b>Precio:</b> {precio:.6g}\n"
                        f"📊 <b>Squeeze:</b> Arranque Alcista | <b>ADX:</b> {v['adx']:.1f}\n"
                        f"📈 <b>RSI:</b> {v['rsi']:.1f} | <b>Volumen:</b> {v['rvol']:.1f}x\n"
                        f"🧠 <b>SMC (LuxAlgo):</b>\n"
                        f"   • {smc['estructura']}\n"
                        f"   • {smc['ob']}\n"
                        f"   • {smc['fvg']}\n"
                        f"🔥 <b>Liq Leviathan (50x/100x):</b>\n"
                        f"   • Longs 100x: {liq['long_100x']:.6g} | 50x: {liq['long_50x']:.6g}\n"
                        f"   • Shorts 100x: {liq['short_100x']:.6g} | 50x: {liq['short_50x']:.6g}\n"
                        f"   • <b>Spot:</b> {liq['nota_spot']}\n"
                        f"🛑 <b>SL ref (1.5 ATR):</b> {sl:.6g}\n"
                        f"🎯 <b>TP ref (3.0 ATR):</b> {tp:.6g}"
                    )
                    enviar_telegram(msg)
                    historial[clave] = datetime.now(timezone.utc).isoformat()
                    alertas_enviadas += 1
                    print(f"[{etiqueta}] Alerta Tendencia enviada: {symbol} ({timeframe})")

            elif tendencia_fondo and retroceso_ema10 and inicio_valle_verde and adx_pullback_ok and vol_ok:
                clave = f"BINGX_SPOT_{timeframe}_{symbol}_PULLBACK_EMA10"
                if not ya_alertado(historial, clave, cooldown_min):
                    smc = analizar_smc_luxalgo(df)
                    liq = calcular_liquidaciones_leviathan(df)
                    sl = precio - (v["atr"] * 1.4)
                    tp = precio + (v["atr"] * 2.8)
                    estado_adx = (
                        f"🔥 ADX Fuerte ({v['adx']:.1f} > 23 y subiendo)"
                        if adx_fuerte_subiendo
                        else f"⚡ ADX Tomando Fuerza ({v['adx']:.1f} < 23 hacia arriba)"
                    )
                    msg = (
                        f"🔵 <b>[{etiqueta}] RETROCESO EMA10 COMPRA ({timeframe.upper()})</b>\n"
                        f"🪙 <b>Par:</b> {symbol}\n"
                        f"💵 <b>Precio:</b> {precio:.6g} (Recuperó EMA 10)\n"
                        f"📊 <b>Momentum:</b> Inicio Valle Verde | {estado_adx}\n"
                        f"📈 <b>RSI:</b> {v['rsi']:.1f} | <b>Volumen:</b> {v['rvol']:.1f}x\n"
                        f"🧠 <b>SMC (LuxAlgo):</b>\n"
                        f"   • {smc['estructura']}\n"
                        f"   • {smc['ob']}\n"
                        f"   • {smc['fvg']}\n"
                        f"🔥 <b>Liq Leviathan (50x/100x):</b>\n"
                        f"   • Longs 100x: {liq['long_100x']:.6g} | 50x: {liq['long_50x']:.6g}\n"
                        f"   • Shorts 100x: {liq['short_100x']:.6g} | 50x: {liq['short_50x']:.6g}\n"
                        f"   • <b>Spot:</b> {liq['nota_spot']}\n"
                        f"🛑 <b>SL ref (1.4 ATR):</b> {sl:.6g}\n"
                        f"🎯 <b>TP ref (2.8 ATR):</b> {tp:.6g}"
                    )
                    enviar_telegram(msg)
                    historial[clave] = datetime.now(timezone.utc).isoformat()
                    alertas_enviadas += 1
                    print(f"[{etiqueta}] Alerta Retroceso EMA10 enviada: {symbol} ({timeframe})")

            elif contexto_bajista and altos_mas_altos and sube_a_ema10 and valle_verde_activo and adx_sin_fuerza and vol_ok:
                clave = f"BINGX_SPOT_{timeframe}_{symbol}_REBOTE_BAJISTA"
                if not ya_alertado(historial, clave, cooldown_min):
                    smc = analizar_smc_luxalgo(df)
                    liq = calcular_liquidaciones_leviathan(df)

                    dist_ema55_pct = ((v["ema55"] - precio) / precio) * 100
                    alto_anterior = df.iloc[-15:-2]["high"].max()

                    if dist_ema55_pct <= 8.0:
                        objetivo_tp = v["ema55"]
                        texto_tp = f"{objetivo_tp:.6g} (EMA 55 a +{dist_ema55_pct:.1f}%)"
                    else:
                        objetivo_tp = alto_anterior if alto_anterior > precio else precio + (v["atr"] * 2.0)
                        dist_alto_pct = ((objetivo_tp - precio) / precio) * 100
                        texto_tp = f"{objetivo_tp:.6g} (Alto anterior a +{dist_alto_pct:.1f}% | EMA55 lejos +{dist_ema55_pct:.1f}%)"

                    sl = precio - (v["atr"] * 1.2)
                    msg = (
                        f"🟡 <b>[{etiqueta}] REBOTE EN BAJISTA COMPRA ({timeframe.upper()})</b>\n"
                        f"🪙 <b>Par:</b> {symbol}\n"
                        f"💵 <b>Precio:</b> {precio:.6g} (Altos + altos sobre EMA 10)\n"
                        f"📊 <b>Momentum:</b> Valle Verde | <b>ADX Débil:</b> {v['adx']:.1f}\n"
                        f"📈 <b>RSI:</b> {v['rsi']:.1f} | <b>Volumen:</b> {v['rvol']:.1f}x\n"
                        f"🧠 <b>SMC (LuxAlgo):</b>\n"
                        f"   • {smc['estructura']}\n"
                        f"   • {smc['ob']}\n"
                        f"   • {smc['fvg']}\n"
                        f"🔥 <b>Liq Leviathan (50x/100x):</b>\n"
                        f"   • Longs 100x: {liq['long_100x']:.6g} | 50x: {liq['long_50x']:.6g}\n"
                        f"   • Shorts 100x: {liq['short_100x']:.6g} | 50x: {liq['short_50x']:.6g}\n"
                        f"   • <b>Spot:</b> {liq['nota_spot']}\n"
                        f"🛑 <b>SL corto (1.2 ATR):</b> {sl:.6g}\n"
                        f"🎯 <b>TP Venta Delicada:</b> {texto_tp}"
                    )
                    enviar_telegram(msg)
                    historial[clave] = datetime.now(timezone.utc).isoformat()
                    alertas_enviadas += 1
                    print(f"[{etiqueta}] Alerta Rebote Bajista enviada: {symbol} ({timeframe})")

            time.sleep(0.35)
        except Exception as e:
            print(f"[{etiqueta}] Error analizando {symbol}: {e}")

    guardar_historial(historial)
    print(f"[{etiqueta}] Escaneo ({timeframe}) finalizado. Alertas enviadas: {alertas_enviadas}")
    if alertas_enviadas == 0:
        enviar_telegram(f"ℹ️ <b>[{etiqueta}] Escaneo ({timeframe.upper()}):</b> 0 monedas disponibles de entrada.")


if __name__ == "__main__":
    enviar_telegram("🏦 <b>=== ANÁLISIS BINGX SPOT (4H / DIARIO) ===</b>")
    escanear_bingx_spot("4h")
    escanear_bingx_spot("1d")
~
