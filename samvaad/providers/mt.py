import config
from config import LANGS
from providers.base import MT, ProviderError, need_key, request


class SarvamMT(MT):
    """Sarvam /translate. Model is configurable; 'sarvam-translate:v1' (all 22 langs) is the default."""
    name = "sarvam"
    model = None
    limit = 2000

    async def translate(self, text, src, tgt):
        r = await request("POST", "https://api.sarvam.ai/translate",
                          headers={"api-subscription-key": need_key("SARVAM_API_KEY")},
                          json={"input": text[:self.limit], "source_language_code": LANGS[src]["sarvam"],
                                "target_language_code": LANGS[tgt]["sarvam"],
                                "model": self.model or config.SARVAM_MT_MODEL})
        return r.json()["translated_text"].strip()


class SarvamMayuraMT(SarvamMT):
    """Same API, older/lighter 11-language model -> a cheap second MT 'provider' for comparison."""
    name = "sarvam-mayura"
    model = "mayura:v1"
    limit = 1000


class MyMemoryMT(MT):
    """MyMemory public API: no key, small free daily quota, lower quality. Last-resort fallback so the demo keeps
    translating when the paid provider is down or out of credits."""
    name = "mymemory"

    async def translate(self, text, src, tgt):
        r = await request("GET", "https://api.mymemory.translated.net/get",
                          params={"q": text[:500], "langpair": f"{LANGS[src]['gtrans']}|{LANGS[tgt]['gtrans']}"})
        j = r.json()
        if str(j.get("responseStatus")) != "200":
            raise ProviderError(f"MyMemory: {j.get('responseDetails')}")
        return j["responseData"]["translatedText"].strip()


class GoogleMT(MT):
    """Official Google Cloud Translation (v2 REST, API key). Optional: needs GOOGLE_API_KEY.
    (The unofficial free endpoint is blocked by Google's anti-bot page on many networks.)"""
    name = "google"

    async def translate(self, text, src, tgt):
        r = await request("POST", "https://translation.googleapis.com/language/translate/v2",
                          params={"key": need_key("GOOGLE_API_KEY")},
                          json={"q": text, "source": LANGS[src]["gtrans"], "target": LANGS[tgt]["gtrans"],
                                "format": "text"})
        return r.json()["data"]["translations"][0]["translatedText"].strip()
