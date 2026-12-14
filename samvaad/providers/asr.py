import config
from config import LANGS
from providers.base import ASR, need_key, request

_NAME2CODE = {v["name"].lower(): k for k, v in LANGS.items()}


def _from_sarvam(code):
    for k, v in LANGS.items():
        if v["sarvam"] == code:
            return k
    return None


class GroqWhisper(ASR):
    name = "groq"

    async def transcribe(self, wav, lang):
        data = {"model": config.GROQ_STT_MODEL, "response_format": "verbose_json", "temperature": "0"}
        if lang:
            data["language"] = LANGS[lang]["whisper"]
        r = await request("POST", "https://api.groq.com/openai/v1/audio/transcriptions",
                          headers={"Authorization": f"Bearer {need_key('GROQ_API_KEY')}"},
                          files={"file": ("a.wav", wav, "audio/wav")}, data=data)
        j = r.json()
        det = lang
        if not lang:
            raw = str(j.get("language", "")).lower()
            det = _NAME2CODE.get(raw) or (raw if raw in LANGS else None)
        return {"text": j.get("text", "").strip(), "lang": det}


class SarvamSTT(ASR):
    name = "sarvam"

    async def transcribe(self, wav, lang):
        data = {"model": config.SARVAM_STT_MODEL, "language_code": LANGS[lang]["sarvam"] if lang else "unknown"}
        r = await request("POST", "https://api.sarvam.ai/speech-to-text",
                          headers={"api-subscription-key": need_key("SARVAM_API_KEY")},
                          files={"file": ("a.wav", wav, "audio/wav")}, data=data)
        j = r.json()
        return {"text": (j.get("transcript") or "").strip(),
                "lang": lang or _from_sarvam(j.get("language_code"))}
