"""The input sanitizer: format-only changes undone, facts never touched (frontend/common/sanitize.py)."""
import pytest

from frontend.common.sanitize import sanitize

CASES = [
    ("Aapka refund **₹1,20,000** kal tak aa jayega.", "Aapka refund ₹1,20,000 kal tak aa jayega."),
    ("Flat ID A-२०४ hai.", "Flat ID A-204 hai."),
    ("YOUR BOOKING IS CONFIRMED, AAPKA PNR 4521367890 HAI.", "Your booking is confirmed, aapka PNR 4521367890 hai."),
    ("- Aapka refund ho gaya\n- Amount: **₹2,500**\n- Date: 5 March 😊", "Aapka refund ho gaya. Amount: ₹2,500. Date: 5 March."),
    ("Meeting 10–12 baje 👍🏽", "Meeting 10-12 baje"),
    ("ji,aapka OTP 4521 hai.Aapka order", "ji, aapka OTP 4521 hai. Aapka order"),
    ("flight 6E-2134,12 Nov ko", "flight 6E-2134, 12 Nov ko"),
    ("Price `₹500` hai", "Price ₹500 hai"),
    ("aapke card ******8149** pe bill hai", "aapke card ****8149 pe bill hai"),
    ("Aapka bib number 4821 hai\n\nMarathon 16 Nov ko hai", "Aapka bib number 4821 hai. Marathon 16 Nov ko hai."),
    ("A B C", "A B C"),
    ("நன்றி\u200b! ௫ நாளில்", "நன்றி! 5 நாளில்"),
]
UNCHANGED = [
    "வாழ்த்துக்கள் Thenral, உங்களுக்கு Senior Analyst offer வந்திருக்கு, CTC ₹14.4 LPA, கூட 300 RSUs கிடைக்கும்.",
    "Dial *121*2# or *99# now", "Card ****8149 se payment hua", "Ticket #TKT8841. confirmed", "area 25 m² aur ½ kg",
    "Email: user_name@gmail.com", "Visit www.irctc.co.in for details.", "2*3 = 6", "time 10:30 and 2.5 kg No.14/7",
    "27 Feb மு.ப. stock issue", "Mtr. No. Extn. தி.நகர் area", "Rs.8,450/- aur ₹1,086.50", "उसका नाम क़ासिम है",
    "NIA 27.10.2023 அன்று RC-01/2022/NIA/CHE என", "PAN KKMPM8255G மற்றும் AADHAAR 3613 0698 6389",
    ("2.0 மிமீ அலுமினியத்தால் தயாரிக்கப்பட்டது, YL1451 ஆனது ANS/BIFMA X5.4-2012 மற்றும் EN 16139:2013/AC:2013 நிலை 2 "
    "ஆகியவற்றின் வலிமைப் பரீட்சையில் தேர்ச்சி பெற்றது."), "क्‍या",
]


@pytest.mark.parametrize("raw,want", CASES)
def test_fixes(raw, want):
    assert sanitize(raw) == want


@pytest.mark.parametrize("raw", UNCHANGED)
def test_leaves_facts_alone(raw):
    assert sanitize(raw) == raw


def test_ids_in_capitals_keep_their_letters():
    out = sanitize("BADHAI HO, KL 37 RA 2431 KA CLAIM PASS HO GAYA. REG-66919960 SE CALL KAREIN")
    assert "KL 37 RA 2431" in out and "REG-66919960" in out and " ka claim" in out


def test_idempotent_and_trace():
    raw = "**AAPKA** bill ₹२,५०० hai 😊\r\n- pay by 5 March"
    fired = []
    once = sanitize(raw, trace=fired)
    assert sanitize(once) == once
    assert {"markdown", "digits", "emoji", "breaks", "newlines"} <= set(fired)


def test_two_shouted_words():
    assert sanitize("Main road AREA-ல 05/11 வரை POWER CUT. Transformer work.").endswith("power cut. Transformer work.")
    assert "BAD NEWS" not in sanitize("BAD NEWS nahi hai, payment ho gaya")


def test_skip_rule():
    assert sanitize("**₹500**", skip={"markdown"}) == "**₹500**"
