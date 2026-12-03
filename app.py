# -*- coding: utf-8 -*-
"""
Mustaqil ish 3. Prompt Engineering: zero-shot va few-shot promptingni taqqoslash.
Vazifa: o'zbekcha qisqa yangilik matnlarini 5 ta toifaga ajratish.
2 model x 2 prompt x 20 test (x takrorlar) -> CSV/JSON, Accuracy, Macro-F1, vaqt, tokenlar.
Muallif: Abdug'aniyev N., 410-guruh
"""
import io
import json
import re
import time
from datetime import datetime

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from google import genai
from google.genai import types

st.set_page_config(page_title="PromptSinov", page_icon="🧪", layout="wide")

TOIFALAR = ["sport", "iqtisodiyot", "texnologiya", "sog'liq", "madaniyat"]

# ---------------- Few-shot namunalari (testga KIRMAYDI) ----------------
NAMUNALAR = [
    ("“Paxtakor” mavsumning so'nggi turida “Nasaf”ni 2:0 hisobida mag'lub etdi.", "sport"),
    ("Markaziy bank asosiy stavkani 13,5 foiz darajasida saqlab qoldi.", "iqtisodiyot"),
    ("Toshkentda yosh rassomlarning “Bahor ranglari” nomli ko'rgazmasi ochildi.", "madaniyat"),
]

# ---------------- Test to'plami: 20 ta matn + etalon toifa ----------------
TESTLAR = [
    (1, "O'zbekiston terma jamoasi Osiyo kubogi saralashida Eron bilan durang o'ynadi.", "sport"),
    (2, "Bokschimiz Bahodir Jalolov navbatdagi jangida raqibini nokautga uchratdi.", "sport"),
    (3, "Shaxmatchi Nodirbek Abdusattorov tez shaxmat bo'yicha turnir g'olibi bo'ldi.", "sport"),
    (4, "Yangi stadion qurilishiga 40 million dollar sarflanadi, u 2027 yilda ochiladi.", "sport"),
    (5, "Yanvar–sentyabr oylarida eksport hajmi 18 foizga oshib, 21 milliard dollarga yetdi.", "iqtisodiyot"),
    (6, "Dollar kursi bir haftada 120 so'mga ko'tarildi.", "iqtisodiyot"),
    (7, "Hukumat kichik biznes uchun soliq imtiyozlarini yana bir yilga uzaytirdi.", "iqtisodiyot"),
    (8, "Toshkent fond birjasida “Uzbekneftegaz” aksiyalari 7 foizga qimmatladi.", "iqtisodiyot"),
    (9, "Mahalliy dasturchilar o'zbek tilini tushunadigan ovozli yordamchi ishlab chiqdi.", "texnologiya"),
    (10, "Respublikada 5G tarmog'i qamrovi 30 ta shaharga kengaytirildi.", "texnologiya"),
    (11, "IT Parkdagi startap bank kartalarini yuz orqali tasdiqlash tizimini taqdim etdi.", "texnologiya"),
    (12, "Samarqandda sun'iy yo'ldosh ma'lumotlarini qayta ishlovchi markaz ishga tushdi.", "texnologiya"),
    (13, "Shifokorlar gripp mavsumi oldidan emlanishni tavsiya qilmoqda.", "sog'liq"),
    (14, "Viloyat shifoxonasida yurak operatsiyalari uchun yangi markaz ochildi.", "sog'liq"),
    (15, "Mutaxassislar kuniga 8 ming qadam yurish qon bosimini pasaytirishini aytdi.", "sog'liq"),
    (16, "Telefon ekraniga uzoq tikilish ko'z charchashiga olib kelishi aniqlandi.", "sog'liq"),
    (17, "Navoiy teatrida “Alpomish” operasining yangi talqini sahnalashtirildi.", "madaniyat"),
    (18, "Buxoroda an'anaviy “Ipak va ziravorlar” festivali bo'lib o'tdi.", "madaniyat"),
    (19, "O'zbek rejissyorining filmi xalqaro kinofestivalda bosh sovrinni qo'lga kiritdi.", "madaniyat"),
    (20, "Abdulla Qodiriyning “O'tkan kunlar” romani yangi tarjimada nashr etildi.", "madaniyat"),
]


def prompt_zero_shot(matn):
    return (
        "Quyidagi yangilik matnini toifaga ajrating.\n"
        f"Toifalar: {', '.join(TOIFALAR)}.\n\n"
        f"Matn: {matn}\n"
        "Toifa:"
    )


def prompt_few_shot(matn):
    qism = [
        "Quyidagi yangilik matnini toifaga ajrating.\n"
        f"Toifalar: {', '.join(TOIFALAR)}.\n"
        "Namunalar:\n"
    ]
    for m, t in NAMUNALAR:
        qism.append(f"Matn: {m}\nToifa: {t}\n")
    qism.append(f"\nMatn: {matn}\nToifa:")
    return "\n".join(qism)


PROMPTLAR = {"zero-shot": prompt_zero_shot, "few-shot": prompt_few_shot}


# ---------------- Javobni baholash ----------------
def normallash(s):
    s = s.lower().strip()
    s = s.replace("‘", "'").replace("’", "'").replace("ʻ", "'").replace("`", "'").replace("ʼ", "'")
    return s


SINONIMLAR = {
    "sport": ["sport"],
    "iqtisodiyot": ["iqtisod"],
    "texnologiya": ["texnolog", "texnika"],
    "sog'liq": ["sog'liq", "sogliq", "salomatlik", "tibbiyot"],
    "madaniyat": ["madaniyat", "san'at"],
}


def toifani_ajratish(javob):
    """Javob matnidan birinchi uchragan toifani topadi (yumshoq baholash)."""
    j = normallash(javob)
    eng_yaqin, pozitsiya = None, 10 ** 9
    for toifa, sozlar in SINONIMLAR.items():
        for s in sozlar:
            p = j.find(s)
            if p != -1 and p < pozitsiya:
                eng_yaqin, pozitsiya = toifa, p
    return eng_yaqin


def format_toza(javob):
    """Javob faqat bitta toifa nomidan iboratmi (qat'iy format)."""
    j = normallash(javob).strip(" .:\"'*\n")
    j = re.sub(r"^toifa\s*:\s*", "", j)
    return j in TOIFALAR


def macro_f1(haqiqiy, bashorat):
    f1lar = []
    for t in TOIFALAR:
        tp = sum(1 for h, b in zip(haqiqiy, bashorat) if h == t and b == t)
        fp = sum(1 for h, b in zip(haqiqiy, bashorat) if h != t and b == t)
        fn = sum(1 for h, b in zip(haqiqiy, bashorat) if h == t and b != t)
        p = tp / (tp + fp) if tp + fp else 0
        r = tp / (tp + fn) if tp + fn else 0
        f1lar.append(2 * p * r / (p + r) if p + r else 0)
    return sum(f1lar) / len(f1lar)


# ---------------- Model chaqiruvi ----------------
def model_chaqirish(client, model, prompt, harorat, max_token):
    t0 = time.perf_counter()
    oxirgi_xato = ""
    for urinish in range(4):
        try:
            r = client.models.generate_content(
                model=model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    temperature=harorat, max_output_tokens=max_token
                ),
            )
            vaqt = time.perf_counter() - t0
            um = getattr(r, "usage_metadata", None)
            kirish = getattr(um, "prompt_token_count", None) if um else None
            chiqish = getattr(um, "candidates_token_count", None) if um else None
            return (r.text or "").strip(), vaqt, kirish, chiqish, ""
        except Exception as e:  # 429 / 503 -> kutib qayta urinish
            oxirgi_xato = str(e)[:200]
            if any(k in oxirgi_xato for k in ["429", "503", "UNAVAILABLE", "RESOURCE_EXHAUSTED"]):
                time.sleep(8 * (urinish + 1))
                continue
            break
    return "", time.perf_counter() - t0, None, None, oxirgi_xato


def api_kalitini_olish():
    try:
        return st.secrets["GEMINI_API_KEY"]
    except Exception:
        return st.sidebar.text_input("Gemini API kaliti", type="password")


# ---------------- Interfeys ----------------
st.title("🧪 PromptSinov")
st.caption("Zero-shot va few-shot promptingni ikki LLM modelida qiyosiy baholash · "
           "vazifa: o'zbekcha yangiliklarni 5 toifaga ajratish")

kalit = api_kalitini_olish()

with st.sidebar:
    st.header("Tajriba sozlamalari")
    model1 = st.text_input("1-model", "gemini-3.5-flash-lite")
    model2 = st.text_input("2-model", "gemini-3.1-flash-lite")
    harorat = st.slider("Temperature", 0.0, 1.0, 0.0, 0.1)
    max_token = st.number_input("Maks. javob tokenlari", 16, 1024, 256, 16)
    takror = st.selectbox("Har bir shart necha marta takrorlansin", [1, 3], index=0)
    pauza = st.slider("So'rovlar orasidagi pauza (s)", 0.0, 10.0, 4.0, 0.5,
                      help="Bepul API limitiga tushmaslik uchun")
    st.divider()
    if st.button("📋 Mavjud modellarni ko'rsatish", width="stretch"):
        if not kalit:
            st.error("API kaliti kiritilmagan.")
        else:
            try:
                nomlar = []
                royxat_client = genai.Client(api_key=kalit)  # client o'chib qolmasligi uchun o'zgaruvchida saqlanadi
                for m in list(royxat_client.models.list()):
                    amallar = getattr(m, "supported_actions", None) or []
                    if not amallar or "generateContent" in amallar:
                        nomlar.append(m.name.replace("models/", ""))
                st.session_state.model_royxati = sorted(nomlar)
            except Exception as e:
                st.error(f"Ro'yxatni olib bo'lmadi: {str(e)[:150]}")
    if st.session_state.get("model_royxati"):
        st.caption("Shu kalit bilan ishlaydigan modellar (nomini nusxalab, yuqoriga yozing):")
        st.code("\n".join(st.session_state.model_royxati), language=None)

if "natijalar" not in st.session_state:
    st.session_state.natijalar = []

tab1, tab2, tab3, tab4 = st.tabs(["▶️ Tajriba", "📊 Natijalar", "🔍 Bitta so'rov", "📄 Test to'plami"])

# ---- 1. Tajriba ----
with tab1:
    modellar = [model1.strip(), model2.strip()]
    jami = len(modellar) * len(PROMPTLAR) * len(TESTLAR) * takror
    bajarilgan = {(r["model"], r["prompt"], r["test_id"], r["urinish"]) for r in st.session_state.natijalar}
    st.write(f"Rejada: **{len(modellar)} model × {len(PROMPTLAR)} prompt × {len(TESTLAR)} test × "
             f"{takror} takror = {jami} ta so'rov**. Bajarilgan: **{len(bajarilgan)}**.")
    st.info("Agar aloqa uzilib qolsa, sahifani yopmang — qayta “Boshlash / davom ettirish” ni bosing, "
            "bajarilganlar takrorlanmaydi.")

    c1, c2 = st.columns(2)
    boshlash = c1.button("▶️ Boshlash / davom ettirish", type="primary", width="stretch")
    if c2.button("🗑 Natijalarni tozalash", width="stretch"):
        st.session_state.natijalar = []
        st.rerun()

    if boshlash:
        if not kalit:
            st.error("API kaliti kiritilmagan.")
            st.stop()
        client = genai.Client(api_key=kalit)
        progress = st.progress(len(bajarilgan) / jami if jami else 0)
        holat = st.empty()
        sana = datetime.now().strftime("%Y-%m-%d")
        for urinish in range(1, takror + 1):
            for model in modellar:
                for p_nomi, p_fn in PROMPTLAR.items():
                    for tid, matn, etalon in TESTLAR:
                        if (model, p_nomi, tid, urinish) in bajarilgan:
                            continue
                        holat.write(f"⏳ {model} · {p_nomi} · test {tid} · urinish {urinish}")
                        prompt = p_fn(matn)
                        javob, vaqt, kir, chiq, xato = model_chaqirish(client, model, prompt, harorat, max_token)
                        bashorat = toifani_ajratish(javob) if javob else None
                        st.session_state.natijalar.append({
                            "sana": sana,
                            "vaqt_belgisi": datetime.now().strftime("%H:%M:%S"),
                            "model": model,
                            "prompt": p_nomi,
                            "test_id": tid,
                            "urinish": urinish,
                            "matn": matn,
                            "etalon": etalon,
                            "javob": javob,
                            "bashorat": bashorat or "",
                            "togri": int(bashorat == etalon),
                            "format_toza": int(format_toza(javob)) if javob else 0,
                            "javob_vaqti_s": round(vaqt, 3),
                            "kirish_token": kir if kir is not None else "N/A",
                            "chiqish_token": chiq if chiq is not None else "N/A",
                            "temperature": harorat,
                            "max_token": max_token,
                            "xato": xato,
                        })
                        bajarilgan.add((model, p_nomi, tid, urinish))
                        progress.progress(len(bajarilgan) / jami)
                        time.sleep(pauza)
        holat.success("✅ Tajriba yakunlandi. “Natijalar” bo'limiga o'ting.")

    if st.session_state.natijalar:
        st.subheader("Oxirgi javoblar")
        df_s = pd.DataFrame(st.session_state.natijalar)
        st.dataframe(df_s[["model", "prompt", "test_id", "urinish", "etalon", "bashorat",
                           "togri", "javob", "javob_vaqti_s"]].tail(10), width="stretch")

# ---- 2. Natijalar ----
with tab2:
    if not st.session_state.natijalar:
        st.info("Hali natija yo'q.")
    else:
        df = pd.DataFrame(st.session_state.natijalar)
        df["kir"] = pd.to_numeric(df["kirish_token"], errors="coerce")
        df["chiq"] = pd.to_numeric(df["chiqish_token"], errors="coerce")
        qatorlar = []
        for (m, p), g in df.groupby(["model", "prompt"]):
            qatorlar.append({
                "model": m,
                "prompt": p,
                "so'rovlar": len(g),
                "Accuracy, %": round(g["togri"].mean() * 100, 1),
                "Macro-F1": round(macro_f1(g["etalon"].tolist(), g["bashorat"].tolist()), 3),
                "Toza format, %": round(g["format_toza"].mean() * 100, 1),
                "O'rt. vaqt, s": round(g["javob_vaqti_s"].mean(), 2),
                "Mediana, s": round(g["javob_vaqti_s"].median(), 2),
                "O'rt. kirish token": round(g["kir"].mean(), 1) if g["kir"].notna().any() else "N/A",
                "O'rt. chiqish token": round(g["chiq"].mean(), 1) if g["chiq"].notna().any() else "N/A",
                "Xatolar": int((g["xato"] != "").sum()),
            })
        jadval = pd.DataFrame(qatorlar)
        st.subheader("Umumiy jadval")
        st.dataframe(jadval, width="stretch")

        fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
        nomlar = [f"{r['model']}\n{r['prompt']}" for r in qatorlar]
        ranglar = ["#4C72B0", "#55A868", "#C44E52", "#8172B2"][: len(nomlar)]
        ax[0].bar(nomlar, jadval["Accuracy, %"], color=ranglar)
        ax[0].set_title("Accuracy, %"); ax[0].set_ylim(0, 105)
        ax[1].bar(nomlar, jadval["Toza format, %"], color=ranglar)
        ax[1].set_title("Ko'rsatmaga mos (toza) format, %"); ax[1].set_ylim(0, 105)
        ax[2].bar(nomlar, jadval["O'rt. vaqt, s"], color=ranglar)
        ax[2].set_title("O'rtacha javob vaqti, s")
        for a in ax:
            a.tick_params(axis="x", labelsize=7)
            a.grid(axis="y", alpha=0.3)
        plt.tight_layout()
        st.pyplot(fig)
        rasm = io.BytesIO(); fig.savefig(rasm, format="png", dpi=150); rasm.seek(0)

        st.subheader("Xato javoblar")
        xatolar = df[df["togri"] == 0][["model", "prompt", "test_id", "urinish", "matn", "etalon", "javob", "xato"]]
        st.dataframe(xatolar, width="stretch") if len(xatolar) else st.success("Xato javob yo'q.")

        st.subheader("Yuklab olish")
        d1, d2, d3, d4 = st.columns(4)
        d1.download_button("⬇️ natijalar.csv", df.drop(columns=["kir", "chiq"]).to_csv(index=False).encode("utf-8-sig"),
                           "natijalar.csv", "text/csv", width="stretch")
        d2.download_button("⬇️ natijalar.json",
                           json.dumps(st.session_state.natijalar, ensure_ascii=False, indent=2).encode("utf-8"),
                           "natijalar.json", "application/json", width="stretch")
        d3.download_button("⬇️ jadval.csv", jadval.to_csv(index=False).encode("utf-8-sig"),
                           "jadval.csv", "text/csv", width="stretch")
        d4.download_button("⬇️ diagramma.png", rasm, "diagramma.png", "image/png", width="stretch")

# ---- 3. Bitta so'rov (himoya uchun) ----
with tab3:
    st.write("Himoyada yangi matnni ikkala model va ikkala prompt bilan sinab ko'rish uchun.")
    yangi = st.text_area("Yangilik matni", "Toshkentda elektromobillar uchun 200 ta yangi quvvatlash shoxobchasi o'rnatildi.")
    if st.button("Sinash"):
        if not kalit:
            st.error("API kaliti kiritilmagan.")
        else:
            client = genai.Client(api_key=kalit)
            for model in [model1.strip(), model2.strip()]:
                for p_nomi, p_fn in PROMPTLAR.items():
                    j, v, k, c, x = model_chaqirish(client, model, p_fn(yangi), harorat, max_token)
                    st.markdown(f"**{model} · {p_nomi}** — {v:.2f} s, tokenlar: {k}/{c}")
                    st.code(j or x)
    with st.expander("Prompt matnlarini ko'rish"):
        st.markdown("**Zero-shot:**"); st.code(prompt_zero_shot("<matn>"))
        st.markdown("**Few-shot:**"); st.code(prompt_few_shot("<matn>"))

# ---- 4. Test to'plami ----
with tab4:
    df_t = pd.DataFrame(TESTLAR, columns=["test_id", "matn", "etalon"])
    st.dataframe(df_t, width="stretch")
    st.download_button("⬇️ test_toplami.csv", df_t.to_csv(index=False).encode("utf-8-sig"),
                       "test_toplami.csv", "text/csv")
    st.caption("Few-shot namunalari (testga kirmaydi):")
    st.dataframe(pd.DataFrame(NAMUNALAR, columns=["matn", "toifa"]), width="stretch")
