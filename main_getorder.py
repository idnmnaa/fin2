from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, PlainTextResponse
from openai import OpenAI, BadRequestError
import os, json, traceback, re
from typing import Optional, Tuple, Dict, Any

app = FastAPI()

CODE_VERSION = "v1.7.0"
print(f"🔁 Starting GPT signal evaluation server — code version: {CODE_VERSION}")

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
if not OPENAI_API_KEY:
    print("⚠️ OPENAI_API_KEY is not set. The /evaluate route will fail until it is provided.")
client = OpenAI(api_key=OPENAI_API_KEY)

MODEL_NAME = os.getenv("MODEL_NAME", "gpt-5-nano").strip()
STRICT_FAIL_ON_UNPARSABLE = os.getenv("STRICT_FAIL_ON_UNPARSABLE", "0").strip() == "1"

# -------- helpers --------

def is_nano_or_mini(model_name: str) -> bool:
    m = model_name.lower()
    return any(k in m for k in ["nano", "mini", "small"])

def parse_json_strict_but_safe(body_bytes: bytes) -> dict:
    tail = body_bytes[-16:] if len(body_bytes) >= 16 else body_bytes
    print(f"📦 Incoming bytes: len={len(body_bytes)} tail={repr(tail)}")
    cleaned = body_bytes.replace(b"\x00", b"")
    start = cleaned.find(b"{")
    end = cleaned.rfind(b"}")
    if start == -1 or end == -1 or end < start:
        raise ValueError("No valid JSON object delimiters found in body")
    s = cleaned[start:end + 1].decode("utf-8", errors="ignore").strip()
    return json.loads(s)

def extract_variant(payload: dict) -> str:
    pass_var = "default"
    try:
        v = None
        if isinstance(payload, dict):
            v = payload.get("variant")
            if v is None:
                meta = payload.get("meta")
                if isinstance(meta, dict):
                    v = meta.get("variant")
        if isinstance(v, str) and v.strip():
            pass_var = v.strip()
    except Exception:
        pass
    return pass_var

def extract_probability(text: str) -> Optional[float]:
    if not text:
        return None
    t = text.strip()
    try:
        val = float(t)
        if 0.0 <= val <= 1.0:
            return val
    except Exception:
        pass
    m = re.search(r"(?<!\d)(?:0(?:\.\d+)?|1(?:\.0+)?)", t)
    if m:
        try:
            val = float(m.group(0))
            if 0.0 <= val <= 1.0:
                return val
        except Exception:
            return None
    return None

def normalize_order_type(x: Any) -> Optional[str]:
    if x is None:
        return None
    if isinstance(x, (int, float)):
        if x > 0: return "BUY"
        if x < 0: return "SELL"
        return None
    s = str(x).strip().upper()
    if s in ("BUY", "B", "LONG"): return "BUY"
    if s in ("SELL", "S", "SHORT"): return "SELL"
    return None

def compute_order_from_payload(payload: dict) -> Dict[str, Optional[float]]:
    entry = payload.get("entry") or payload.get("price")
    atr = payload.get("atr")
    slm = payload.get("sl_mult_atr") or payload.get("sl_mult") or payload.get("slMultiple") or payload.get("slM")
    tpm = payload.get("tp_mult_atr") or payload.get("tp_mult") or payload.get("tpMultiple") or payload.get("tpM")

    # order type guess from several common fields
    otype = normalize_order_type(
        payload.get("orderType")
        or payload.get("side")
        or payload.get("direction")
        or payload.get("dir")
        or payload.get("signal_dir")
    )

    price = entry if isinstance(entry, (int, float)) else None
    sl = tp = None

    if isinstance(price, (int, float)) and isinstance(atr, (int, float)) and isinstance(slm, (int, float)) and isinstance(tpm, (int, float)) and otype in ("BUY", "SELL"):
        if otype == "BUY":
            sl = price - slm * atr
            tp = price + tpm * atr
        else:  # SELL
            sl = price + slm * atr
            tp = price - tpm * atr

    return {"type": otype, "price": price, "sl": sl, "tp": tp}

def extract_first_json_object(text: str) -> Optional[dict]:
    """
    Finds the first well-formed JSON object in text by brace matching (ignores braces inside strings).
    """
    if not text:
        return None
    start = text.find("{")
    if start < 0:
        return None
    depth = 0
    in_str = False
    esc = False
    end = None
    for i in range(start, len(text)):
        c = text[i]
        if in_str:
            if esc:
                esc = False
            elif c == "\\":
                esc = True
            elif c == '"':
                in_str = False
        else:
            if c == '"':
                in_str = True
            elif c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
                if depth == 0:
                    end = i
                    break
    if end is None:
        return None
    try:
        return json.loads(text[start:end+1])
    except Exception:
        return None

def build_args(system_prompt: str, user_payload: str, *, primary_tokens=3, retry_tokens=6, retry=False):
    args = {
        "model": MODEL_NAME,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_payload},
        ],
        "n": 1,
    }
    if is_nano_or_mini(MODEL_NAME):
        args["max_completion_tokens"] = retry_tokens if retry else primary_tokens
        # nano/mini: no temperature, no stop
    else:
        args["max_tokens"] = retry_tokens if retry else primary_tokens
        args["temperature"] = 0
        args["stop"] = ["\n"]
    return args

def auto_heal_and_call(args):
    try:
        return client.chat.completions.create(**args)
    except BadRequestError as e:
        msg = str(e)
        print("⚠️ BadRequestError, attempting auto-fix:", msg)
        # Strip named unsupported params
        for p in re.findall(r"Unsupported parameter: '([^']+)'", msg):
            args.pop(p, None)
        # Common swaps
        if "max_tokens" in msg and "Unsupported" in msg:
            args.pop("max_tokens", None)
            args["max_completion_tokens"] = args.get("max_completion_tokens", 6)
        if "max_completion_tokens" in msg and "Unsupported" in msg:
            args.pop("max_completion_tokens", None)
            args["max_tokens"] = args.get("max_tokens", 6)
        if "temperature" in msg and "Unsupported" in msg:
            args.pop("temperature", None)
        if "stop" in msg and "Unsupported" in msg:
            args.pop("stop", None)
        return client.chat.completions.create(**args)

# -------- routes --------

@app.get("/health")
async def health():
    return {"status": "ok", "version": CODE_VERSION, "model": MODEL_NAME}

@app.post("/evaluate")
async def evaluate(request: Request):
    print(f"\n📥 New request — version: {CODE_VERSION}")
    try:
        body_bytes = await request.body()
        preview = body_bytes[:400]
        print("Raw request (first 400 bytes):", preview.decode("utf-8", errors="ignore"))

        try:
            payload = parse_json_strict_but_safe(body_bytes)
        except Exception as pe:
            print("❌ JSON parse error:", str(pe))
            traceback.print_exc()
            return JSONResponse(status_code=400, content={"error": "Invalid JSON", "details": str(pe), "version": CODE_VERSION})

        print("Parsed JSON OK. Keys:", list(payload.keys()))
        compact_json = json.dumps(payload, separators=(",", ":"))
        variant = extract_variant(payload)
        print(f"🔧 Variant: {variant}")

        if variant == "get_order":
            # ----- GET_ORDER variant -----
            sys1 = 'Output ONLY this one-line JSON: {"p":<0..1>,"type":"BUY|SELL","price":<num>,"sl":<num>,"tp":<num>}. No text.'
            args = build_args(sys1, compact_json, primary_tokens=18, retry_tokens=28, retry=False)
            resp = auto_heal_and_call(args)
            reply = (resp.choices[0].message.content or "").strip()
            print("🧠 GPT raw reply (get_order try1):", repr(reply))

            # Try to parse JSON
            obj = extract_first_json_object(reply)
            prob = None
            out_type = out_price = out_sl = out_tp = None

            if isinstance(obj, dict):
                # p may be labeled 'p' or 'prob' by some models
                p_key = "p" if "p" in obj else ("prob" if "prob" in obj else None)
                if p_key:
                    try:
                        prob = float(obj[p_key])
                    except Exception:
                        pass
                out_type = normalize_order_type(obj.get("type"))
                out_price = obj.get("price")
                out_sl = obj.get("sl")
                out_tp = obj.get("tp")

            if prob is None:
                # Extract from text if needed
                prob = extract_probability(reply)

            # If any order fields missing, compute from payload
            need_compute = (out_type is None) or (out_price is None) or (out_sl is None) or (out_tp is None)
            if need_compute:
                computed = compute_order_from_payload(payload)
                out_type = out_type or computed["type"]
                out_price = out_price if isinstance(out_price, (int, float)) else computed["price"]
                out_sl = out_sl if isinstance(out_sl, (int, float)) else computed["sl"]
                out_tp = out_tp if isinstance(out_tp, (int, float)) else computed["tp"]

            if prob is None:
                msg = "Model did not return a numeric probability"
                print(f"⚠️ {msg}. Using fallback.")
                if STRICT_FAIL_ON_UNPARSABLE:
                    return JSONResponse(status_code=502, content={"error": msg, "version": CODE_VERSION, "model": MODEL_NAME})
                prob = 0.5

            prob = min(1.0, max(0.0, prob))
            result = {
                "variant": "get_order",
                "probability": prob,
                "order": {"type": out_type, "price": out_price, "sl": out_sl, "tp": out_tp},
                "version": CODE_VERSION,
                "model": MODEL_NAME,
            }
            print(f"✅ Final get_order: {result}")
            return result

        else:
            # ----- DEFAULT variant -----
            sys1 = "Output a single number in [0,1]. No text."
            args = build_args(sys1, compact_json, primary_tokens=3, retry_tokens=6, retry=False)
            resp = auto_heal_and_call(args)
            reply = (resp.choices[0].message.content or "").strip()
            print("🧠 GPT raw reply (default try1):", repr(reply))

            prob = extract_probability(reply)
            if prob is None:
                sys2 = "ONLY digits for a number in [0,1]. Example: 0.73"
                args2 = build_args(sys2, compact_json, primary_tokens=3, retry_tokens=6, retry=True)
                resp2 = auto_heal_and_call(args2)
                reply2 = (resp2.choices[0].message.content or "").strip()
                print("🧠 GPT raw reply (default try2):", repr(reply2))
                prob = extract_probability(reply2)

            if prob is None:
                msg = "Model did not return a numeric probability"
                print(f"⚠️ {msg}. Using fallback.")
                if STRICT_FAIL_ON_UNPARSABLE:
                    return JSONResponse(status_code=502, content={"error": msg, "version": CODE_VERSION, "model": MODEL_NAME})
                prob = 0.5

            prob = min(1.0, max(0.0, prob))
            result = {"variant": "default", "probability": prob, "version": CODE_VERSION, "model": MODEL_NAME}
            print(f"✅ Final default: {result}")
            return result

    except BadRequestError as e:
        print("❌ OpenAI BadRequestError:", str(e))
        return JSONResponse(status_code=400, content={"error": str(e), "version": CODE_VERSION})
    except Exception as e:
        print("❌ Unhandled ERROR:", str(e))
        traceback.print_exc()
        return JSONResponse(status_code=500, content={"error": str(e), "version": CODE_VERSION})

@app.get("/", response_class=PlainTextResponse)
async def root():
    return f"OK: {CODE_VERSION}\n"
