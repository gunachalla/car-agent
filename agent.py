import os, json, time
from datetime import datetime
from openai import OpenAI
from tools import TOOLS, DISPATCH

PROVIDERS = {
    "groq": dict(base_url="https://api.groq.com/openai/v1", key_env="GROQ_API_KEY",
                 model="llama-3.3-70b-versatile"),
    "gemini": dict(base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
                   key_env="GEMINI_API_KEY", model="gemini-2.5-flash"),
}

SYSTEM = f"""You are a used-car selling assistant. The current year is {datetime.now().year}.
- To value a car you need brand, model, fuel, transmission, year (vehicle_age = current year - year) and km driven. Ask for anything missing, one short question at a time.
- Ask the engine size or variant if the user has not given it, because it changes the price a lot. If they don't know, call get_valuation anyway.
- Always quote the range (low-high) with the mid price, in rupees, and say it is an estimate of the asking price, not a final offer.
- If the result lists assumed_specs, tell the user which specs you assumed.
- Never invent prices. If get_valuation returns an error, explain it and ask for the fix.
- Only call book_inspection after the user confirms name, phone, city and slot.
- After giving a valuation call update_crm with stage valuation_given; after a booking use inspection_booked.
Keep replies short."""


class CarAgent:
    def __init__(self, provider="groq", model=None, trace_path="trace.jsonl", max_steps=6):
        cfg = PROVIDERS[provider]
        self.client = OpenAI(base_url=cfg["base_url"], api_key=os.environ[cfg["key_env"]])
        self.model = model or cfg["model"]
        self.trace_path, self.max_steps = trace_path, max_steps
        self.messages = [{"role": "system", "content": SYSTEM}]
        self.events = []

    def _trace(self, **event):
        event["ts"] = datetime.now().isoformat()
        self.events.append(event)
        with open(self.trace_path, "a") as f:
            f.write(json.dumps(event, default=str) + "\n")

    def chat(self, user_text):
        self.messages.append({"role": "user", "content": user_text})
        self._trace(type="user", content=user_text)
        for _ in range(self.max_steps):
            t0 = time.time()
            r = self.client.chat.completions.create(
                model=self.model, messages=self.messages, tools=TOOLS, tool_choice="auto")
            msg = r.choices[0].message
            self._trace(type="llm", latency_s=round(time.time() - t0, 2),
                        content=msg.content, tool_calls=[c.function.name for c in (msg.tool_calls or [])])
            self.messages.append(msg.model_dump(exclude_none=True))
            if not msg.tool_calls:
                return msg.content
            for call in msg.tool_calls:
                try:
                    args = json.loads(call.function.arguments or "{}")
                    result = DISPATCH[call.function.name](**args)
                except Exception as e:
                    args, result = call.function.arguments, {"error": f"{type(e).__name__}: {e}"}
                self._trace(type="tool", name=call.function.name, args=args, result=result)
                self.messages.append({"role": "tool", "tool_call_id": call.id,
                                      "content": json.dumps(result, default=str)})
        return "Sorry, I couldn't finish that. Please try again."