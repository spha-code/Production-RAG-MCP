# backend/tools.py - deterministic tools for general-mode questions (Phase 1 · PR 5)
"""Provider-agnostic tools that run in the backend before the LLM:

- calculator: safe AST-based arithmetic (% / ** / functions like sqrt, log, sin;
  "15% of 80" is understood). No eval().
- weather: current conditions + today/tomorrow forecast from Open-Meteo
  (free, no API key), for questions like "What is the weather in Berlin today?"

Both return None / raise quietly when they do not apply, so the normal
web-search / LLM pipeline handles everything else. TOOLS_ENABLED=false turns
them off.
"""
import ast
import math
import os
import re

import requests

GEO_URL = "https://geocoding-api.open-meteo.com/v1/search"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
WEATHER_SOURCE_URL = "https://open-meteo.com/"
WEATHER_TIMEOUT = 8.0

# WMO weather interpretation codes (Open-Meteo)
WMO_CODES = {
    0: "clear sky", 1: "mainly clear", 2: "partly cloudy", 3: "overcast",
    45: "fog", 48: "depositing rime fog",
    51: "light drizzle", 53: "moderate drizzle", 55: "dense drizzle",
    56: "light freezing drizzle", 57: "dense freezing drizzle",
    61: "slight rain", 63: "moderate rain", 65: "heavy rain",
    66: "light freezing rain", 67: "heavy freezing rain",
    71: "slight snow", 73: "moderate snow", 75: "heavy snow", 77: "snow grains",
    80: "slight rain showers", 81: "moderate rain showers", 82: "violent rain showers",
    85: "slight snow showers", 86: "heavy snow showers",
    95: "thunderstorm", 96: "thunderstorm with slight hail", 99: "thunderstorm with heavy hail",
}


def enabled() -> bool:
    """TOOLS_ENABLED (default true), read on every call so tests can flip it."""
    return os.getenv("TOOLS_ENABLED", "true").strip().lower() not in ("0", "false", "no", "off")


# ============================================================
# Calculator
# ============================================================
_FUNCS = {
    "sqrt": math.sqrt, "abs": abs, "round": round, "pow": pow,
    "sin": math.sin, "cos": math.cos, "tan": math.tan,
    "log": math.log, "log10": math.log10, "exp": math.exp,
    "floor": math.floor, "ceil": math.ceil, "min": min, "max": max,
}
_FUNC_CALL = re.compile(r"\b(" + "|".join(sorted(_FUNCS, key=len, reverse=True)) + r")\s*\(")
_LEADING_WORDS = re.compile(
    r"^(what\s+is|what's|whats|calculate|compute|evaluate|solve|how\s+much\s+is|"
    r"what\s+does|please|can\s+you\s+calculate)\s+", re.I)
_PERCENT_OF = re.compile(r"(\d+(?:\.\d+)?)\s*%\s*of\s*(\d+(?:\.\d+)?)", re.I)
_MATH_CHARS = re.compile(r"^[\d\s+\-*/%().,]+$")


def _eval_node(node):
    if isinstance(node, ast.Expression):
        return _eval_node(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        value = _eval_node(node.operand)
        return +value if isinstance(node.op, ast.UAdd) else -value
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div,
                                                           ast.FloorDiv, ast.Mod, ast.Pow)):
        left, right = _eval_node(node.left), _eval_node(node.right)
        if isinstance(node.op, ast.Pow):
            if abs(right) > 1000:
                raise ValueError("exponent too large")
        return {
            ast.Add: lambda a, b: a + b, ast.Sub: lambda a, b: a - b,
            ast.Mult: lambda a, b: a * b, ast.Div: lambda a, b: a / b,
            ast.FloorDiv: lambda a, b: a // b, ast.Mod: lambda a, b: a % b,
            ast.Pow: lambda a, b: a ** b,
        }[type(node.op)](left, right)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _FUNCS:
        args = [_eval_node(a) for a in node.args]
        if len(args) > 4:
            raise ValueError("too many arguments")
        return _FUNCS[node.func.id](*args)
    raise ValueError("unsupported expression")


def _normalise_expression(question: str) -> str | None:
    text = (question or "").strip()
    text = text.replace("×", "*").replace("÷", "/").replace("−", "-").replace("^", "**")
    text = _LEADING_WORDS.sub("", text)
    text = text.rstrip("?= \t\n")
    text = _PERCENT_OF.sub(r"((\1/100)*\2)", text)
    # Allow only numbers/operators and whitelisted function names.
    probe = _FUNC_CALL.sub("(", text)
    if not _MATH_CHARS.match(probe):
        return None
    if not re.search(r"\d", text):
        return None
    # Require a real operation (operator or function call), not just a number.
    if not re.search(r"[+\-*/%]", probe) and "(" not in text:
        return None
    expr = re.sub(r"\s+", "", text)
    return expr or None


def try_calculate(question: str) -> dict | None:
    """Evaluate a pure arithmetic question safely.

    Returns {"expression", "result", "answer"} or None when the question is not
    a self-contained arithmetic expression."""
    try:
        expr = _normalise_expression(question)
        if not expr:
            return None
        if len(expr) > 200:
            return None
        tree = ast.parse(expr, mode="eval")
        value = _eval_node(tree)
        if isinstance(value, complex) or isinstance(value, bool):
            return None
        if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
            return None
        if isinstance(value, float) and abs(value - round(value)) < 1e-9:
            value = int(round(value))
        elif isinstance(value, float):
            value = round(value, 8)
        result = str(value)
        display = expr
        plain = _LEADING_WORDS.sub("", (question or "").strip()).rstrip("?= \t\n")
        if _PERCENT_OF.search(plain):
            display = re.sub(r"\s+", " ", plain).strip()      # keep "15% of 80 = 12" readable
        return {"expression": expr, "result": result, "answer": f"{display} = {result}"}
    except Exception:
        return None


# ============================================================
# Weather (Open-Meteo, no API key)
# ============================================================
_WEATHER_WORD = re.compile(r"\b(weather|forecast|temperature|raining|rain|snow|snowing|sunny|windy|wind)\b", re.I)
_PLACE = re.compile(
    r"\b(?:weather|forecast|temperature|rain|raining|snow|snowing|sunny|windy|wind)\b"
    r"[^?]*?\b(?:in|for|at)\s+([A-Za-zÀ-ÖØ-öø-ÿ][A-Za-zÀ-ÖØ-öø-ÿ'’.\- ]{1,60}?)"
    r"(?=\s+(?:today|tonight|tomorrow|now|right now|this (?:morning|afternoon|evening|week)|next week)\b|[?,.]|$)",
    re.I,
)


def extract_location(question: str) -> str | None:
    """'What is the weather in Berlin today?' -> 'Berlin'."""
    q = (question or "").strip()
    match = _PLACE.search(q)
    if not match:
        return None
    place = match.group(1).strip(" .'-")
    place = re.sub(r"\s+", " ", place)
    return place[:60] or None


def is_weather_question(question: str) -> bool:
    q = question or ""
    return bool(_WEATHER_WORD.search(q)) and extract_location(q) is not None


def fetch_weather(place: str, days: int = 2) -> dict:
    """Geocode the place and fetch current + daily forecast from Open-Meteo."""
    geo = requests.get(GEO_URL, params={"name": place, "count": 1, "language": "en", "format": "json"},
                       timeout=WEATHER_TIMEOUT)
    geo.raise_for_status()
    results = geo.json().get("results") or []
    if not results:
        raise LookupError(f"location '{place}' not found")
    location = results[0]
    response = requests.get(FORECAST_URL, params={
        "latitude": location["latitude"], "longitude": location["longitude"],
        "current": "temperature_2m,apparent_temperature,relative_humidity_2m,weather_code,wind_speed_10m",
        "daily": "weather_code,temperature_2m_max,temperature_2m_min,precipitation_probability_max",
        "timezone": "auto", "forecast_days": max(1, min(days, 5)),
    }, timeout=WEATHER_TIMEOUT)
    response.raise_for_status()
    return {"location": location, "forecast": response.json()}


def _code_text(code) -> str:
    try:
        return WMO_CODES.get(int(code), "unknown conditions")
    except (TypeError, ValueError):
        return "unknown conditions"


def format_weather(data: dict) -> dict:
    """Turn an Open-Meteo response into a short deterministic answer + source."""
    location = data.get("location") or {}
    forecast = data.get("forecast") or {}
    current = forecast.get("current") or {}
    daily = forecast.get("daily") or {}
    name = location.get("name") or "the location"
    country = location.get("country") or ""
    label = f"{name}, {country}".strip(", ")

    current_bits = []
    if current.get("temperature_2m") is not None:
        current_bits.append(f"{current['temperature_2m']}°C")
    if current.get("apparent_temperature") is not None:
        current_bits.append(f"feels like {current['apparent_temperature']}°C")
    if current.get("weather_code") is not None:
        current_bits.append(_code_text(current["weather_code"]))
    if current.get("relative_humidity_2m") is not None:
        current_bits.append(f"humidity {current['relative_humidity_2m']}%")
    if current.get("wind_speed_10m") is not None:
        current_bits.append(f"wind {current['wind_speed_10m']} km/h")

    lines = []
    if current_bits:
        lines.append(f"Current weather in {label}: " + ", ".join(current_bits) + ".")

    def day_line(index: int, title: str) -> str | None:
        try:
            high = (daily.get("temperature_2m_max") or [])[index]
            low = (daily.get("temperature_2m_min") or [])[index]
            code = (daily.get("weather_code") or [])[index]
            prob = (daily.get("precipitation_probability_max") or [None] * (index + 1))[index]
        except (IndexError, TypeError):
            return None
        bits = []
        if code is not None:
            bits.append(_code_text(code))
        if high is not None and low is not None:
            bits.append(f"high {high}°C / low {low}°C")
        if prob is not None:
            bits.append(f"precipitation chance {prob}%")
        return f"{title} in {name}: " + ", ".join(bits) + "." if bits else None

    dates = daily.get("time") or []
    if dates:
        today = day_line(0, "Today")
        if today:
            lines.append(today)
    if len(dates) > 1:
        tomorrow = day_line(1, "Tomorrow")
        if tomorrow:
            lines.append(tomorrow)

    if not lines:
        raise ValueError("empty forecast")
    lines.append("Source: Open-Meteo (https://open-meteo.com/).")
    answer = "\n".join(lines)
    return {"answer": answer, "source_title": f"Open-Meteo weather for {name}",
            "url": WEATHER_SOURCE_URL}


def weather_answer(question: str, fetcher=None) -> dict | None:
    """Deterministic weather answer for weather questions, or None if not applicable/failed."""
    if not is_weather_question(question):
        return None
    place = extract_location(question)
    if not place:
        return None
    fetcher = fetcher or fetch_weather
    try:
        data = fetcher(place)
        return format_weather(data)
    except Exception as exc:
        print(f"⚠️ Weather tool failed for {place!r}: {type(exc).__name__}: {str(exc)[:120]}")
        return None
