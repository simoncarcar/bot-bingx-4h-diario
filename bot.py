import os
import sys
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

    return df


MIS_MONEDAS = ["BTC", "ETH", "NEO", "ADA", "DOT", "XRP", "SOL", "LINK"]


def crear_exchange(nombre_real, es_futuros):
    if nombre_real == "bingx":
        return ccxt.bingx({
            "enableRateLimit": True,
            "options": {"defaultType": "swap" if es_futuros else "spot"},
        })
    elif nombre_real == "okx":
        return ccxt.okx({
            "enableRateLimit": True,
            "options": {"defaultType": "swap" if es_futuros else "spot"},
        })


def obtener_top_pares(exchange, nombre_real, es_futuros):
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

        if es_futuros and symbol.endswith("/USDT:USDT"):
            pares.append((symbol, float(vol)))
        elif not es_futuros and symbol.endswith("/USDT") and ":" not in symbol:
            pares.append((symbol, float(vol)))

    pares.sort(key=lambda item: item.__getitem__(1), reverse=True)
    lista_final = [p.__getitem__(0) for p in pares[:100]]

    for moneda in MIS_MONEDAS:
        simbolo_obj = f"{moneda}/USDT:USDT" if es_futuros else f"{moneda}/USDT"
        if simbolo_obj in tickers and simbolo_obj not in lista_final:
            lista_final.append(simbolo_obj)

    return lista_final


def escanear_exchange(nombre_real, etiqueta_visual, modo, timeframe):
    es_futuros = modo == "futuros"
    cooldown_map = {"15m": 60, "1h": 120, "4h": 240}
    cooldown_min = cooldown_map.get(timeframe, 60)

    print(f"Iniciando escaneo {etiqueta_visual} - {modo.upper()} ({timeframe})...")
    try:
        exchange = crear_exchange(nombre_real, es_futuros)
        top100 = obtener_top_pares(exchange, nombre_real, es_futuros)
    except Exception as e:
        print(f"No se pudo conectar a {etiqueta_visual} ({modo} {timeframe}): {e}")
        enviar_telegram(f"⚠️ <b>{etiqueta_visual} {modo.upper()} ({timeframe}):</b> Sin acceso temporal desde el servidor.")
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
            par_limpio = symbol.replace(":USDT", "")

            adx_ok = v["adx"] > 18
            vol_ok = v["rvol"] >= 1.0

            # --- 1. ESTRATEGIA ALCISTA DE TENDENCIA (LONG / COMPRA SPOT) ---
            emas_bull = precio > v["ema200"] and v["ema10"] > v["ema30"] > v["ema55"]
            sqz_bull = (
                v["sqz_val"] > 0
                and v["sqz_val"] > prev["sqz_val"]
                and (prev["sqz_on"] or prev["sqz_val"] <= 0 or prev2["sqz_val"] <= 0)
            )
            rsi_bull = 45 <= v["rsi"] <= 72

            if emas_bull and sqz_bull and adx_ok and vol_ok and rsi_bull:
                clave = f"{etiqueta_visual}_{modo}_{timeframe}_{par_limpio}_LONG"
                if not ya_alertado(historial, clave, cooldown_min):
                    sl = precio - (v["atr"] * 1.5)
                    tp = precio + (v["atr"] * 3.0)
                    titulo = (
                        f"🟢 [{etiqueta_visual}] POSIBLE LONG (FUTUROS {timeframe})"
                        if es_futuros
                        else f"🟢 [{etiqueta_visual}] POSIBLE COMPRA (SPOT {timeframe.upper()})"
                    )
                    msg = (
                        f"<b>{titulo}</b>\n"
                        f"🪙 <b>Par:</b> {par_limpio}\n"
                        f"💵 <b>Precio:</b> {precio:.6g}\n"
                        f"📊 <b>Squeeze:</b> Arranque Alcista | <b>ADX:</b> {v['adx']:.1f}\n"
                        f"📈 <b>RSI:</b> {v['rsi']:.1f} | <b>Volumen:</b> {v['rvol']:.1f}x\n"
                        f"🛑 <b>SL ref (1.5 ATR):</b> {sl:.6g}\n"
                        f"🎯 <b>TP ref (3.0 ATR):</b> {tp:.6g}"
                    )
                    enviar_telegram(msg)
                    historial[clave] = datetime.now(timezone.utc).isoformat()
                    alertas_enviadas += 1
                    print(f"[{etiqueta_visual}] Alerta enviada: {par_limpio} ({timeframe}) LONG")

            # --- 2. CAZA DE REBOTES CONTRATENDENCIA (EXCLUSIVO SPOT 1H) ---
            elif (not es_futuros) and timeframe == "1h":
                rebote_ema = precio > v["ema10"] and precio < v["ema200"]
                rebote_sqz = (
                    v["sqz_val"] > prev["sqz_val"]
                    and prev["sqz_val"] > prev2["sqz_val"]
                    and prev2["sqz_val"] < 0
                )
                rebote_rsi = 30 <= v["rsi"] <= 55
                rebote_vol = v["rvol"] >= 1.2

                if rebote_ema and rebote_sqz and rebote_rsi and rebote_vol:
                    clave = f"{etiqueta_visual}_spot_1h_{par_limpio}_REBOTE"
                    if not ya_alertado(historial, clave, cooldown_min):
                        sl = precio - (v["atr"] * 1.2)
                        tp = precio + (v["atr"] * 2.0)
                        msg = (
                            f"🟡 <b>[{etiqueta_visual}] POSIBLE REBOTE (SPOT 1H)</b>\n"
                            f"🪙 <b>Par:</b> {par_limpio}\n"
                            f"💵 <b>Precio:</b> {precio:.6g}\n"
                            f"📊 <b>Squeeze:</b> Giro Alcista | <b>EMA10:</b> Superada\n"
                            f"📈 <b>RSI:</b> {v['rsi']:.1f} | <b>Volumen:</b> {v['rvol']:.1f}x\n"
                            f"🛑 <b>SL corto (1.2 ATR):</b> {sl:.6g}\n"
                            f"🎯 <b>TP corto (2.0 ATR):</b> {tp:.6g}"
                        )
                        enviar_telegram(msg)
                        historial[clave] = datetime.now(timezone.utc).isoformat()
                        alertas_enviadas += 1
                        print(f"[{etiqueta_visual}] Alerta REBOTE enviada: {par_limpio} (1H)")

            # --- 3. ESTRATEGIA BAJISTA (SOLO SHORT EN FUTUROS) ---
            if es_futuros:
                emas_bear = precio < v["ema200"] and v["ema10"] < v["ema30"] < v["ema55"]
                sqz_bear = (
                    v["sqz_val"] < 0
                    and v["sqz_val"] < prev["sqz_val"]
                    and (prev["sqz_on"] or prev["sqz_val"] >= 0 or prev2["sqz_val"] >= 0)
                )
                rsi_bear = 28 <= v["rsi"] <= 55

                if emas_bear and sqz_bear and adx_ok and vol_ok and rsi_bear:
                    clave = f"{etiqueta_visual}_{modo}_{timeframe}_{par_limpio}_SHORT"
                    if not ya_alertado(historial, clave, cooldown_min):
                        sl = precio + (v["atr"] * 1.5)
                        tp = precio - (v["atr"] * 3.0)
                        msg = (
                            f"🔴 <b>[{etiqueta_visual}] POSIBLE SHORT (FUTUROS {timeframe})</b>\n"
                            f"🪙 <b>Par:</b> {par_limpio}\n"
                            f"💵 <b>Precio:</b> {precio:.6g}\n"
                            f"📊 <b>Squeeze:</b> Arranque Bajista | <b>ADX:</b> {v['adx']:.1f}\n"
                            f"📉 <b>RSI:</b> {v['rsi']:.1f} | <b>Volumen:</b> {v['rvol']:.1f}x\n"
                            f"🛑 <b>SL ref (1.5 ATR):</b> {sl:.6g}\n"
                            f"🎯 <b>TP ref (3.0 ATR):</b> {tp:.6g}"
                        )
                        enviar_telegram(msg)
                        historial[clave] = datetime.now(timezone.utc).isoformat()
                        alertas_enviadas += 1
                        print(f"[{etiqueta_visual}] Alerta enviada: {par_limpio} ({timeframe}) SHORT")

            time.sleep(0.35)
        except Exception as e:
            print(f"[{etiqueta_visual}] Error analizando {symbol}: {e}")

    guardar_historial(historial)
    print(f"[{etiqueta_visual}] Escaneo {modo} ({timeframe}) finalizado. Alertas enviadas: {alertas_enviadas}")
    if alertas_enviadas == 0:
        enviar_telegram(f"ℹ️ <b>[{etiqueta_visual}] Escaneo {modo.upper()} ({timeframe.upper()}):</b> 0 monedas disponibles de entrada.")


if __name__ == "__main__":
    modo_arg = sys.argv.__getitem__(1).lower() if len(sys.argv) > 1 else "todos"

    if modo_arg == "bingx":
        enviar_telegram("🏦 <b>=== ANÁLISIS BINGX ===</b>")
        escanear_exchange("bingx", "BINGX", "futuros", "15m")
        escanear_exchange("bingx", "BINGX", "spot", "1h")
        escanear_exchange("bingx", "BINGX", "spot", "4h")
    elif modo_arg == "pionex":
        enviar_telegram("🏦 <b>=== ANÁLISIS PIONEX ===</b>")
        escanear_exchange("okx", "PIONEX", "futuros", "15m")
        escanear_exchange("okx", "PIONEX", "spot", "1h")
        escanear_exchange("okx", "PIONEX", "spot", "4h")
    else:
        enviar_telegram("🏦 <b>=== ANÁLISIS BINGX ===</b>")
        escanear_exchange("bingx", "BINGX", "futuros", "15m")
        escanear_exchange("bingx", "BINGX", "spot", "1h")
        escanear_exchange("bingx", "BINGX", "spot", "4h")

        enviar_telegram("🏦 <b>=== ANÁLISIS PIONEX ===</b>")
        escanear_exchange("okx", "PIONEX", "futuros", "15m")
        escanear_exchange("okx", "PIONEX", "spot", "1h")
        escanear_exchange("okx", "PIONEX", "spot", "4h")

