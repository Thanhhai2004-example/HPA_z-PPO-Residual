"""Dựng báo cáo PBL5 (.docx) từ file mẫu của khoa.

py -3.11 bao_cao/build_report.py [đường_dẫn_mẫu.docx]
-> bao_cao/BaoCao_PBL5.docx
Ký hiệu trong chuỗi: **đậm**, *nghiêng*, _{chỉ số dưới}, ^{chỉ số trên}, ==tô vàng (chỗ cần tự điền)==
"""
import copy
import os
import re
import sys

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK, WD_COLOR_INDEX, WD_TAB_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
TEMPLATE = sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser(r"~\Downloads\Báo cáo PBL5 Hệ thống máy tính.docx")
OUT = os.environ.get("REPORT_OUT", os.path.join(HERE, "BaoCao_PBL5.docx"))
FIG = os.path.join(HERE, "figs")
RES = os.path.join(ROOT, "results", "paper")

TITLE = ("ĐIỀU KHIỂN BÁM TƯ THẾ QUADROTOR BẰNG HỌC TĂNG CƯỜNG PHẦN DƯ KẾT HỢP PID "
         "VÀ MẠNG ATTENTION LỊCH SỬ – XEM TRƯỚC")
SHORT = "Điều khiển bám tư thế quadrotor bằng PID và PPO phần dư"
try:                # thông tin cá nhân để trong file riêng, không đưa lên git (.gitignore)
    from personal import EMAIL
except ImportError:
    EMAIL = "email@example.com"
FS = 13            # cỡ chữ theo mẫu
LINE = 1.3         # giãn dòng theo mẫu

doc = Document(TEMPLATE)
body = doc.element.body
for el in list(body):
    if el.tag != qn("w:sectPr"):
        body.remove(el)

# ---------------------------------------------------------------- styles
for sid, size in (("Heading 1", FS), ("Heading 2", FS), ("Heading 3", FS)):
    st = doc.styles[sid]
    st.font.name = "Times New Roman"; st.font.size = Pt(size); st.font.bold = True
    st.font.italic = sid == "Heading 3"; st.font.color.rgb = RGBColor(0, 0, 0)
    rpr = st.element.get_or_add_rPr(); rf = rpr.find(qn("w:rFonts"))
    if rf is None:
        rf = OxmlElement("w:rFonts"); rpr.append(rf)
    for k in ("w:asciiTheme", "w:hAnsiTheme", "w:eastAsiaTheme", "w:cstheme"):
        rf.attrib.pop(qn(k), None)
    for k in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
        rf.set(qn(k), "Times New Roman")
    pf = st.paragraph_format
    pf.space_before = Pt(10 if sid == "Heading 1" else 6); pf.space_after = Pt(4)
    pf.line_spacing = LINE; pf.keep_with_next = True

sec = doc.sections[0]
sec.different_first_page_header_footer = True
sec.top_margin = sec.bottom_margin = sec.left_margin = sec.right_margin = Cm(2.54)

CITE = {}
FIG_ORDER = ["he_thong", "mang_hpa", "fig4", "kl", "fig7", "metrics_bar", "fig5", "ss4", "ss5", "ss7"]
TAB_ORDER = ["params", "norm", "ppo", "train", "rmse", "abl", "cmp", "ss_rmse", "modules"]


def label(m):
    kind, k = m.group(1), m.group(2)
    return ("Hình %d" % (FIG_ORDER.index(k) + 1)) if kind == "fig" else ("Bảng %d" % (TAB_ORDER.index(k) + 1))


def cite(m):
    k = m.group(1)
    if k not in CITE:
        CITE[k] = len(CITE) + 1
    return "[%d]" % CITE[k]


TOKEN = re.compile(r"(\*\*.+?\*\*|\*.+?\*|_\{.+?\}|\^\{.+?\}|==.+?==)")


def runs(p, text, size=FS, bold=False, italic=False, font="Times New Roman"):
    text = re.sub(r"\[@(\w+)\]", cite, text)
    text = re.sub(r"\[\[(fig|tab):(\w+)\]\]", label, text)
    for tok in TOKEN.split(text):
        if not tok:
            continue
        b, i, sub, sup, hl = bold, italic, False, False, False
        if tok.startswith("**"):
            tok, b = tok[2:-2], True
        elif tok.startswith("=="):
            tok, hl = tok[2:-2], True
        elif tok.startswith("*"):
            tok, i = tok[1:-1], True
        elif tok.startswith("_{"):
            tok, sub = tok[2:-1], True
        elif tok.startswith("^{"):
            tok, sup = tok[2:-1], True
        r = p.add_run(tok)
        r.font.name = font; r.font.size = Pt(size); r.bold = b; r.italic = i
        r._element.rPr.rFonts.set(qn("w:eastAsia"), font)
        if sub: r.font.subscript = True
        if sup: r.font.superscript = True
        if hl: r.font.highlight_color = WD_COLOR_INDEX.YELLOW
    return p


def fmt(p, align=WD_ALIGN_PARAGRAPH.JUSTIFY, first=0.75, before=0, after=3, line=LINE, keep=False):
    pf = p.paragraph_format
    pf.alignment = align; pf.first_line_indent = Cm(first) if first else Cm(0)
    pf.space_before = Pt(before); pf.space_after = Pt(after); pf.line_spacing = line
    if keep: pf.keep_with_next = True
    return p


def P(text, **kw):
    size = kw.pop("size", FS)
    return fmt(runs(doc.add_paragraph(), text, size=size), **kw)


def H1(text):
    p = doc.add_paragraph(style="Heading 1"); runs(p, text, bold=True); return p


def H2(text):
    p = doc.add_paragraph(style="Heading 2"); runs(p, text, bold=True); return p


def BUL(items, size=FS):
    for it in items:
        p = doc.add_paragraph()
        runs(p, "–  " + it, size=size)
        pf = p.paragraph_format
        pf.left_indent = Cm(1.0); pf.first_line_indent = Cm(-0.5)
        pf.space_after = Pt(2); pf.line_spacing = LINE; pf.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY


EQN = [0]


def EQ(text):
    EQN[0] += 1
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.tab_stops.add_tab_stop(Cm(8.0), WD_TAB_ALIGNMENT.CENTER)
    pf.tab_stops.add_tab_stop(Cm(16.0), WD_TAB_ALIGNMENT.RIGHT)
    pf.space_before = Pt(2); pf.space_after = Pt(4); pf.line_spacing = LINE
    runs(p, "\t"); runs(p, text, italic=True); runs(p, f"\t({EQN[0]})")
    return EQN[0]


FIGN, TABN = [0], [0]


def FIGURE(path, caption, width=15.5, key=None):
    FIGN[0] += 1
    assert FIG_ORDER.index(key) + 1 == FIGN[0], key
    p = doc.add_paragraph(); p.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.keep_with_next = True; p.paragraph_format.space_before = Pt(4)
    p.add_run().add_picture(path, width=Cm(width))
    c = doc.add_paragraph()
    runs(c, f"Hình {FIGN[0]}. ", bold=True); runs(c, caption)
    fmt(c, align=WD_ALIGN_PARAGRAPH.CENTER, first=0, after=8)
    return FIGN[0]


def set_cell_border(cell):
    tcPr = cell._tc.get_or_add_tcPr(); b = OxmlElement("w:tcBorders")
    for e in ("top", "left", "bottom", "right"):
        x = OxmlElement(f"w:{e}"); x.set(qn("w:val"), "single"); x.set(qn("w:sz"), "4"); x.set(qn("w:color"), "000000")
        b.append(x)
    tcPr.append(b)


def shade(cell, color="E8EEF5"):
    tcPr = cell._tc.get_or_add_tcPr(); s = OxmlElement("w:shd")
    s.set(qn("w:val"), "clear"); s.set(qn("w:color"), "auto"); s.set(qn("w:fill"), color); tcPr.append(s)


def TABLE(caption, rows, widths, size=11, align_first_left=True, key=None):
    TABN[0] += 1
    assert TAB_ORDER.index(key) + 1 == TABN[0], key
    c = doc.add_paragraph()
    runs(c, f"Bảng {TABN[0]}. ", bold=True); runs(c, caption)
    fmt(c, align=WD_ALIGN_PARAGRAPH.CENTER, first=0, before=6, after=3, keep=True)
    t = doc.add_table(rows=len(rows), cols=len(rows[0])); t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, row in enumerate(rows):
        for j, val in enumerate(row):
            cell = t.cell(i, j); cell.width = Cm(widths[j]); set_cell_border(cell)
            p = cell.paragraphs[0]
            runs(p, str(val), size=size, bold=(i == 0))
            p.paragraph_format.alignment = (WD_ALIGN_PARAGRAPH.LEFT if (j == 0 and align_first_left) or i == 0 and j == 0
                                            else WD_ALIGN_PARAGRAPH.CENTER)
            if i == 0:
                p.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER; shade(cell)
            p.paragraph_format.space_after = Pt(1); p.paragraph_format.space_before = Pt(1)
            p.paragraph_format.line_spacing = 1.1
            if i < len(rows) - 1:
                p.paragraph_format.keep_with_next = True
    sp = doc.add_paragraph(); fmt(sp, first=0, after=4, line=1.0)
    return TABN[0]


def page_break():
    doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)


def add_page_field(p):
    r = p.add_run(); r.font.name = "Times New Roman"; r.font.size = Pt(11)
    for kind, text in (("begin", None), (None, "PAGE"), ("end", None)):
        if kind:
            f = OxmlElement("w:fldChar"); f.set(qn("w:fldCharType"), kind); r._element.append(f)
        else:
            it = OxmlElement("w:instrText"); it.set(qn("xml:space"), "preserve"); it.text = text; r._element.append(it)


# ---------------------------------------------------------------- header / footer
hp = sec.header.paragraphs[0] if sec.header.paragraphs else sec.header.add_paragraph()
for r in list(hp.runs):
    r._element.getparent().remove(r._element)
runs(hp, SHORT, size=11, italic=True); hp.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.RIGHT
fp = sec.footer.paragraphs[0] if sec.footer.paragraphs else sec.footer.add_paragraph()
fp.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER; add_page_field(fp)

# ================================================================ BÌA
def cover_line(text, size=FS, bold=False, before=0, after=0, italic=False):
    p = doc.add_paragraph(); runs(p, text, size=size, bold=bold, italic=italic)
    fmt(p, align=WD_ALIGN_PARAGRAPH.CENTER, first=0, before=before, after=after, line=1.15)
    return p


cover_line("==TÊN TRƯỜNG ĐẠI HỌC==", size=14, bold=True)
cover_line("==KHOA ...==", size=14, bold=True, after=4)
cover_line("――――――  ✦  ――――――", size=12)
cover_line("BÁO CÁO ĐỒ ÁN PBL5", size=20, bold=True, before=90, after=10)
cover_line("Học phần: ==Hệ thống máy tính==", size=14, italic=True, after=50)
cover_line("ĐỀ TÀI", size=14, bold=True, after=8)
cover_line(TITLE, size=17, bold=True, after=80)
for lab, val in (("Sinh viên thực hiện", "==Họ và tên=="), ("Mã số sinh viên", "==MSSV=="), ("Lớp", "==Lớp=="),
                 ("Email", EMAIL), ("Giảng viên hướng dẫn", "==Học hàm, học vị, họ tên GVHD==")):
    p = doc.add_paragraph(); pf = p.paragraph_format
    pf.left_indent = Cm(3.0); pf.tab_stops.add_tab_stop(Cm(9.0)); pf.line_spacing = 1.3
    runs(p, lab, size=FS); runs(p, "\t: "); runs(p, val, size=FS, bold=True)
cover_line("==Địa điểm==, tháng 11 năm 2026", size=FS, italic=True, before=110)
page_break()

# ================================================================ TIÊU ĐỀ + TÓM TẮT (theo mẫu)
p = doc.add_paragraph(style="IEEETitle"); runs(p, TITLE, size=16, bold=True); fmt(p, align=WD_ALIGN_PARAGRAPH.CENTER, first=0, after=6, line=1.15)
p = doc.add_paragraph(style="IEEEAuthorName"); runs(p, "==Họ và tên sinh viên==", size=FS); fmt(p, align=WD_ALIGN_PARAGRAPH.CENTER, first=0, after=0)
p = doc.add_paragraph(); runs(p, EMAIL, size=FS, italic=True); fmt(p, align=WD_ALIGN_PARAGRAPH.CENTER, first=0, after=10)

p = doc.add_paragraph(style="IEEEAbtract")
runs(p, "Tóm tắt—", bold=True, italic=True)
runs(p, "Bộ điều khiển PID được dùng rộng rãi cho vòng tư thế của quadrotor nhưng có độ trễ pha và sai số dao động khi "
        "bám quỹ đạo biến thiên theo thời gian dưới tác động của nhiễu. Báo cáo này trình bày việc xây dựng một hệ thống "
        "điều khiển bám tư thế theo hướng học tăng cường phần dư: một policy học bằng thuật toán PPO tạo ra mô-men bù "
        "cộng vào đầu ra của PID nền. Policy dùng bộ mã hóa Transformer trên chuỗi gồm 64 quan sát gần nhất và 128 điểm "
        "tham chiếu tương lai, có khối chuẩn hóa tiền xử lý và mã hóa loại token. Toàn bộ hệ thống được tự cài đặt: "
        "môi trường mô phỏng động lực học tư thế tích phân RK4, bộ PID, mạng policy và critic, vòng huấn luyện PPO trên "
        "GPU và các công cụ đánh giá. Hai đặc trưng sinh ra từ hành động (mô-men phần dư và đạo hàm của nó) được chuẩn hóa "
        "bằng hằng số cố định để cùng thang đo với các đặc trưng góc. Trên kịch bản kiểm tra 20 s có nhiễu, "
        "RMSE bám tư thế (roll/pitch/yaw) giảm từ 0.79/1.02/1.19° của PID xuống 0.12/0.47/0.50°, và còn "
        "0.03/0.035/0.04° sau giai đoạn quá độ. So với PPO dùng mạng MLP, reward cuối quá trình huấn luyện tốt hơn 64% "
        "và quá trình học ổn định hơn rõ rệt.", italic=False)
fmt(p, first=0, after=4)
p = doc.add_paragraph()
runs(p, "Từ khóa: ", bold=True, italic=True)
runs(p, "quadrotor, điều khiển tư thế, học tăng cường phần dư, PPO, Transformer, PID.", italic=True)
fmt(p, first=0, after=8)

# ================================================================ 1. GIỚI THIỆU
H1("1. Giới thiệu")
P("Quadrotor là đối tượng phi tuyến, có ghép chéo giữa các trục và chịu nhiễu khí động học. Vòng điều khiển tư thế là "
  "vòng trong cùng: mọi nhiệm vụ ở mức cao hơn (giữ vị trí, bám quỹ đạo, bay theo điểm) đều phụ thuộc vào việc góc "
  "roll, pitch, yaw bám đúng giá trị đặt. Trong thực tế, vòng này thường do bộ PID đảm nhiệm vì đơn giản, dễ chỉnh và "
  "có thể chạy trên vi điều khiển [@astrom], [@bouab]. Tuy nhiên khi tham chiếu thay đổi liên tục theo thời gian, PID chỉ phản ứng "
  "sau khi sai số đã xuất hiện, nên luôn có độ trễ pha; khi có nhiễu tuần hoàn, sai số dao động theo chu kỳ không triệt "
  "tiêu được. Tăng hệ số để giảm sai số lại dễ làm hệ dao động và bão hòa cơ cấu chấp hành.")
P("Học tăng cường sâu (DRL) cho phép học trực tiếp chính sách điều khiển từ tương tác với mô hình mô phỏng [@koch], [@hwangbo]. "
  "Thay vì thay thế hoàn toàn bộ điều khiển kinh điển, hướng học tăng cường phần dư (residual RL) giữ lại PID làm nền "
  "và chỉ học phần bù cộng thêm [@johannink], [@silver]. Cách này có hai lợi ích: hệ thống vẫn ổn định ngay từ đầu quá trình học "
  "nhờ PID, và mạng chỉ cần học phần mà PID làm chưa tốt. Để bù được độ trễ pha, policy cần biết tham chiếu sắp tới "
  "(thông tin xem trước, tương tự điều khiển preview [@tomizuka]) và cần biết diễn biến gần đây của hệ (thông tin lịch sử). "
  "Kiến trúc HPA-PPO [@hpa] kết hợp hai nguồn thông tin này trong một chuỗi và xử lý bằng cơ chế attention.")
P("Mục tiêu của đồ án là tự xây dựng hoàn chỉnh một hệ thống điều khiển bám tư thế theo hướng trên và đánh giá nó một "
  "cách định lượng. Các công việc chính gồm:")
BUL(["xây dựng môi trường mô phỏng động lực học tư thế quadrotor có nhiễu, tích phân RK4 với bước 5 ms;",
     "cài đặt bộ PID nền và cơ chế cộng mô-men phần dư;",
     "cài đặt mạng policy/critic dựa trên Transformer với chuỗi lịch sử – xem trước, cùng thuật toán PPO chạy trên GPU;",
     "thiết kế cách chuẩn hóa đặc trưng đầu vào để các đặc trưng có cùng thang đo;",
     "đánh giá trên kịch bản kiểm tra, so sánh với PID và PPO dùng MLP, thực hiện thí nghiệm loại bỏ (ablation) "
     "và phân tích độ ổn định của quá trình học."])
P("Phần còn lại của báo cáo gồm: mục 2 tóm tắt các phương pháp liên quan; mục 3 trình bày thiết kế hệ thống; mục 4 "
  "trình bày thực nghiệm, kết quả và đối chiếu với công bố gốc; mục 5 là kết luận và hướng phát triển.")

# ================================================================ 2. LIÊN QUAN
H1("2. Các nghiên cứu/phương pháp liên quan")
H2("2.1. Điều khiển PID cho tư thế quadrotor")
P("PID tính tín hiệu điều khiển từ sai số, tích phân sai số và đạo hàm. Với quadrotor, PID tư thế thường được tách "
  "theo từng trục và đạt chất lượng chấp nhận được quanh điểm treo [@bouab]. Một biến thể phổ biến là lấy khâu D trên tín "
  "hiệu đo (−K_{d}η̇) thay vì trên sai số (K_{d}ė): cách này tránh xung đạo hàm khi giá trị đặt thay đổi đột ngột và "
  "được dùng trong nhiều bộ điều khiển bay, trong đó có PX4 [@px4]; đổi lại, khâu D không còn chứa thành phần bù tiến "
  "theo tốc độ của tham chiếu [@astrom]. Hạn chế chung của PID là chỉ phản hồi theo sai số hiện tại, không dùng được thông tin "
  "về tham chiếu tương lai.")
H2("2.2. Học tăng cường sâu cho điều khiển")
P("Các thuật toán DRL phổ biến gồm DQN cho không gian hành động rời rạc [@mnih]; DDPG [@lillicrap], TD3 [@fujimoto] và SAC [@haarnoja] cho "
  "không gian liên tục theo hướng off-policy; và PPO [@ppo] theo hướng on-policy. PPO giới hạn mức thay đổi của chính "
  "sách giữa hai lần cập nhật bằng hàm mục tiêu cắt (clipped objective), kết hợp ước lượng lợi thế GAE [@gae], nên ổn "
  "định và ít nhạy với siêu tham số. Koch và cộng sự [@koch] cho thấy PPO học được điều khiển tốc độ góc của quadrotor tốt "
  "hơn DDPG và TRPO; Hwangbo và cộng sự [@hwangbo] huấn luyện mạng nơ-ron điều khiển trực tiếp quadrotor thật. Các thư viện như "
  "Stable-Baselines3 [@sb3] cung cấp cài đặt chuẩn của những thuật toán này.")
H2("2.3. Học tăng cường phần dư và mô hình hóa chuỗi")
P("Học phần dư [@johannink], [@silver] cộng đầu ra của policy vào một bộ điều khiển có sẵn, giúp học nhanh và an toàn hơn so với "
  "học từ đầu. Về mặt kiến trúc, Transformer [@vaswani] dùng self-attention để mỗi phần tử trong chuỗi tổng hợp thông tin từ "
  "mọi phần tử khác; LayerNorm [@ln] chuẩn hóa từng mẫu theo chiều đặc trưng nên phù hợp với chuỗi và với dữ liệu không "
  "dừng của học tăng cường. HPA-PPO [@hpa] đưa hai ý này vào điều khiển tư thế: ghép H quan sát gần nhất và P điểm tham "
  "chiếu tương lai thành một chuỗi, chiếu qua khối chuẩn hóa tiền xử lý (PreProcNorm), cộng mã hóa vị trí và mã hóa "
  "loại token, rồi đưa vào Transformer encoder để sinh mô-men phần dư. Hệ thống trong đồ án được xây dựng theo kiến "
  "trúc này; phần đối chiếu kết quả với [@hpa] được gom lại ở mục 4.5.")

# ================================================================ 3. PHƯƠNG PHÁP
H1("3. Phương pháp thực hiện")
H2("3.1. Tổng quan hệ thống")
P("[[fig:he_thong]] mô tả vòng điều khiển. Ở mỗi bước 5 ms, bộ PID nền tính mô-men u_{pid} từ sai số tư thế. Policy HPA nhận "
  "chuỗi 64 quan sát gần nhất và 128 điểm tham chiếu tương lai, sinh hành động a ∈ [−1, 1]^{3}, được nhân với hệ số "
  "5 N·m để thành mô-men phần dư Δu. Tổng u = u_{pid} + Δu tác động vào mô hình động lực học tư thế. Trong huấn luyện, "
  "policy được cập nhật bằng PPO; khi đánh giá, policy chạy tất định (lấy giá trị trung bình của phân phối).")
FIGURE(os.path.join(FIG, "he_thong.png"), "Sơ đồ vòng điều khiển bám tư thế với PID nền và policy HPA sinh mô-men phần dư", 16, key="he_thong")

H2("3.2. Mô hình động lực học tư thế")
P("Trạng thái gồm ba góc Euler η = [φ, θ, ψ] và đạo hàm của chúng. Mô hình quay của thân cứng có ma sát nhớt và nhiễu "
  "ngoài được viết cho từng trục:")
EQ("φ̈ = [ −k_{f1}φ̇ + (I_{y} − I_{z}) θ̇ψ̇ + u_{φ} ] / I_{x} + d_{1}(t)")
EQ("θ̈ = [ −k_{f2}θ̇ + (I_{z} − I_{x}) φ̇ψ̇ + u_{θ} ] / I_{y} + d_{2}(t)")
EQ("ψ̈ = [ −k_{f3}ψ̇ + (I_{x} − I_{y}) φ̇θ̇ + u_{ψ} ] / I_{z} + d_{3}(t)")
P("Nhiễu là tổng các thành phần điều hòa d_{1} = −0.5 sin 15t, d_{2} = 0.5 cos 10t, d_{3} = 1.5 sin 5t. Hệ (1)–(3) "
  "được tích phân bằng Runge–Kutta bậc 4 với bước dt = 5 ms; mỗi episode dài 20 s tương ứng 4000 bước. Tham chiếu "
  "là φ_{d} = (π/18) sin(1.2πt), θ_{d} = (π/18) sin(1.2πt + π/3), ψ_{d} = (π/12) sin(0.8πt + π/6), tức biên độ "
  "10°, 10° và 15°. Khi huấn luyện, trạng thái đầu được lấy ngẫu nhiên (góc có độ lệch chuẩn 5°, vận tốc góc 0.2 "
  "rad/s) để policy tổng quát hơn; episode dừng sớm với phạt −200 nếu góc vượt 60° hoặc vận tốc góc vượt 15 rad/s. "
  "Các tham số được tổng hợp trong [[tab:params]].")
TABLE("Tham số mô hình và bộ điều khiển nền", [
    ["Tham số", "Giá trị", "Ghi chú"],
    ["Mô-men quán tính I_{x}, I_{y}, I_{z}", "0.5, 0.5, 0.7 kg·m^{2}", ""],
    ["Hệ số cản k_{f1}, k_{f2}, k_{f3}", "0.3, 0.3, 0.3", "ma sát nhớt"],
    ["Bước mô phỏng / độ dài episode", "5 ms / 20 s (4000 bước)", "RK4"],
    ["K_{p} (roll, pitch, yaw)", "200, 200, 150", ""],
    ["K_{i}", "0.8, 1.0, 1.2", ""],
    ["K_{d}", "5, 6, 5", "khâu D trên tín hiệu đo"],
    ["Giới hạn mô-men phần dư", "±5 N·m mỗi trục", "Δu = 5·a"],
], [6.0, 5.0, 4.5], key="params")

H2("3.3. Bộ điều khiển PID nền và mô-men phần dư")
P("Với sai số e = η_{d} − η, bộ PID nền được cài theo dạng khâu D trên tín hiệu đo:")
EQ("u_{pid} = K_{p} e + K_{i} ∫ e dt − K_{d} η̇")
P("Lựa chọn này là dạng PID chuẩn trong các bộ điều khiển bay (mục 2.1). Nó cho đáp ứng không có xung đạo hàm, nhưng "
  "vì không có thành phần K_{d}η̇_{d} nên sai số bám quỹ đạo của PID lớn hơn dạng K_{d}ė; đây chính là phần mà policy "
  "phần dư cần học bù. Tín hiệu điều khiển tổng là:")
EQ("u_{t} = u_{pid,t} + Δu_{t},     Δu_{t} = 5 · a_{t},   a_{t} ∈ [−1, 1]^{3}")

H2("3.4. Không gian quan sát và chuẩn hóa đầu vào")
P("Mỗi bước, môi trường cung cấp một vector quan sát 15 chiều o_{t} = [e_{t}, ė_{t}, η_{t}, Δu_{t−1}, Δu̇_{t−1}], "
  "trong đó Δu_{t−1} là mô-men phần dư ở bước trước và Δu̇_{t−1} = (Δu_{t−1} − Δu_{t−2})/dt là đạo hàm của nó. "
  "Hai đặc trưng cuối giúp policy biết mình vừa tác động thế nào để tạo ra tín hiệu điều khiển trơn. Thông tin xem "
  "trước tại mỗi thời điểm tương lai là p = [η_{d}, η̇_{d}] ∈ R^{6}.")
P("Các đặc trưng này có bản chất khác nhau. e, ė, η là đại lượng góc và vận tốc góc, có đơn vị rad, rad/s và độ lớn "
  "tự nhiên dưới 1. Δu và Δu̇ là đại lượng sinh ra từ chính hành động của policy, có đơn vị N·m và N·m/s. Riêng Δu̇ "
  "là sai phân chia cho bước thời gian nên chứa hệ số 1/dt = 200: chỉ cần hành động thay đổi 0.1 giữa hai bước, Δu̇ "
  "đã bằng 0.1 · 5 / 0.005 = 100 N·m/s. Độ lớn của nó vì vậy phụ thuộc vào bước mô phỏng chứ không phản ánh trạng "
  "thái vật lý của hệ. Khối PreProcNorm phía sau dùng LayerNorm, chuẩn hóa cả vector của một token với cùng một hệ số, "
  "nên không cân bằng được thang đo giữa các đặc trưng bên trong một token; việc này phải làm ngay ở đầu vào.")
P("Hệ thống chuẩn hóa hai đặc trưng sinh ra từ hành động bằng hằng số cố định, dựa trên giới hạn mô-men phần dư "
  "5 N·m (Δu = 5 · a):")
EQ("x_{Δu} = Δu_{t−1} / 5 = a_{t−1} ∈ [−1, 1]")
EQ("x_{Δu̇} = Δu̇_{t−1} · dt / 5 = a_{t−1} − a_{t−2} ∈ [−2, 2]")
P("Nói cách khác, mạng nhận trực tiếp hành động ở bước trước và độ thay đổi của hành động giữa hai bước liên tiếp. "
  "[[tab:norm]] tổng hợp cách xử lý từng đặc trưng. Phép chuẩn hóa này có các tính chất sau:")
BUL(["không làm mất thông tin: giá trị vật lý khôi phục được bằng cách nhân ngược lại với 5 và 5/dt;",
     "dùng hằng số cố định, không cần ước lượng hay lưu trung bình và độ lệch chuẩn từ dữ liệu, nên không thay đổi "
     "theo giai đoạn huấn luyện;",
     "được áp dụng giống hệt khi huấn luyện, khi đánh giá và trong chương trình điều khiển PX4 (cấu hình chuẩn hóa được "
     "lưu cùng mô hình);",
     "các đặc trưng còn lại (e, ė, η và token xem trước η_{d}, η̇_{d}) vốn có đơn vị góc với độ lớn dưới 1 nên được "
     "giữ nguyên ý nghĩa vật lý."])
TABLE("Cách xử lý các đặc trưng đầu vào (độ lớn đo khi bắt đầu và khi kết thúc huấn luyện)", [
    ["Đặc trưng", "Đơn vị gốc", "Cách xử lý", "Giá trị đưa vào mạng", "|giá trị| TB đầu / cuối"],
    ["e (sai số góc)", "rad", "giữ nguyên", "e", "0.015 / 0.0018"],
    ["ė (sai số vận tốc góc)", "rad/s", "giữ nguyên", "ė", "0.060 / 0.029"],
    ["η (góc tư thế)", "rad", "giữ nguyên", "η", "0.13 / 0.13"],
    ["Δu_{t−1} (mô-men phần dư)", "N·m", "chia cho 5", "a_{t−1} ∈ [−1, 1]", "0.11 / 0.50"],
    ["Δu̇_{t−1} (đạo hàm của Δu)", "N·m/s", "nhân với dt/5", "a_{t−1} − a_{t−2}", "0.15 / 0.053"],
    ["η_{d}, η̇_{d} (xem trước)", "rad, rad/s", "giữ nguyên", "η_{d}, η̇_{d}", "không đổi (biên độ ≤ 0.66)"],
], [4.4, 1.9, 2.4, 3.3, 4.0], size=10.5, key="norm")
P("Sau chuẩn hóa, mọi đặc trưng đều nằm trong cùng cỡ 0.01–0.5. Một hạn chế còn lại là sai số e vừa quan trọng nhất "
  "vừa nhỏ nhất, và càng nhỏ khi policy càng tốt (từ 0.015 xuống 0.0018 rad); mạng tự khuếch đại nó qua trọng số của "
  "lớp chiếu tuyến tính trong PreProcNorm.")

H2("3.5. Mạng policy HPA")
P("Kiến trúc mạng được minh họa ở [[fig:mang_hpa]]. Chuỗi đầu vào gồm H = 64 token lịch sử (o_{t−63}, …, o_{t}, tương ứng "
  "0.32 s) và P = 128 token xem trước (p_{t+1}, …, p_{t+128}, tương ứng 0.64 s). Các khối chính:")
BUL(["**PreProcNorm:** mỗi token được chiếu tuyến tính lên d = 64 chiều, chuẩn hóa bằng LayerNorm rồi qua ReLU. "
     "Token lịch sử (15 chiều) và token xem trước (6 chiều) có hai phép chiếu riêng. Số token không đổi; chỉ số chiều "
     "của mỗi token đổi thành 64. LayerNorm đưa mỗi token về thang xấp xỉ 1, để thông tin trạng thái không bị lấn át "
     "bởi các thành phần cộng thêm phía sau.",
     "**Mã hóa vị trí (PE):** vector sin/cos cố định PE(pos, 2i) = sin(pos/10000^{2i/d}), "
     "PE(pos, 2i+1) = cos(pos/10000^{2i/d}) cho 192 vị trí, giúp attention phân biệt thứ tự thời gian.",
     "**Mã hóa loại token:** ma trận học được E ∈ R^{2×64}; hàng 0 cộng vào token lịch sử, hàng 1 cộng vào token "
     "xem trước.",
     "**Transformer encoder:** 2 lớp, 4 head, mạng truyền thẳng 128 chiều, dropout 0.1.",
     "**Đầu ra:** véc-tơ tại vị trí H − 1 (bước hiện tại) r = f_{H−1} được chiếu thành giá trị trung bình "
     "μ = tanh(W r + b); hành động lấy mẫu từ phân phối Gauss chéo với độ lệch chuẩn học được (khởi tạo log σ = −2). "
     "Critic dùng cùng kiến trúc bộ mã hóa nhưng tham số riêng, đầu ra là giá trị V(s)."])
FIGURE(os.path.join(FIG, "mang_hpa.png"), "Kiến trúc mạng policy HPA (critic có cùng bộ mã hóa)", 16, key="mang_hpa")
P("Phương pháp đối chứng PPO-MLP dùng cùng chuỗi đầu vào nhưng làm phẳng thành một vector 1728 chiều rồi đưa qua hai "
  "lớp kết nối đầy đủ 256 nơ-ron với hàm kích hoạt tanh.")

H2("3.6. Hàm thưởng")
P("Hàm thưởng phạt sai số bám, năng lượng điều khiển và độ thay đổi của tín hiệu điều khiển tổng:")
EQ("r_{t} = −κ Σ|e_{i,t}| − χ Σ u_{i,t}^{2} − ϖ Σ (u_{i,t} − u_{i,t−1})^{2}")
P("với κ = 100 (sai số tính bằng rad), χ = 0.001, ϖ = 0.1. Bộ trọng số này được chọn để số hạng sai số chiếm ưu thế "
  "(93–99% giá trị reward khi chạy PID); với ϖ lớn hơn, nhiễu khám phá làm số hạng độ trơn lấn át tín hiệu học. Khi "
  "học, reward được nhân 0.1 để ổn định việc học hàm giá trị; mọi giá trị reward trong báo cáo là giá trị thật chưa "
  "nhân. Với PID thuần, tổng reward một episode kiểm tra là −17 983.")

H2("3.7. Thuật toán huấn luyện PPO")
P("Mỗi lần cập nhật dùng một episode (4000 mẫu). Lợi thế được ước lượng bằng GAE với δ_{t} = r_{t} + γV(s_{t+1}) − "
  "V(s_{t}) và Â_{t} = Σ_{l}(γλ)^{l}δ_{t+l}. Với tỉ số ρ_{t} = π_{θ}(a_{t}|s_{t}) / π_{θold}(a_{t}|s_{t}), hàm "
  "mục tiêu được cực đại hóa là:")
EQ("L = E[ min(ρ_{t}Â_{t}, clip(ρ_{t}, 1−ε, 1+ε)Â_{t}) ] − c_{1} E[(V(s_{t}) − R_{t})^{2}] + c_{2} E[S(π_{θ})]")
P("Dữ liệu một episode được duyệt K = 10 lần theo mini-batch 64 mẫu (khoảng 630 bước gradient mỗi episode), lợi thế "
  "được chuẩn hóa trong từng mini-batch, gradient được cắt theo chuẩn 0.5. [[tab:ppo]] liệt kê các siêu tham số. Hai đại "
  "lượng dùng để theo dõi độ ổn định là KL trung bình giữa chính sách trước và sau cập nhật, và tỉ lệ mẫu bị cắt "
  "(clip fraction, tỉ lệ mẫu có |ρ_{t} − 1| > ε, nằm trong [0, 1]).")
TABLE("Siêu tham số của mạng và thuật toán PPO", [
    ["Siêu tham số", "Giá trị", "Siêu tham số", "Giá trị"],
    ["Learning rate (Adam)", "3·10^{−4}", "Hệ số chiết khấu γ", "0.99"],
    ["Mini-batch", "64", "GAE λ", "0.95"],
    ["Số epoch mỗi cập nhật K", "10", "Ngưỡng cắt ε", "0.2"],
    ["Hệ số hàm giá trị c_{1}", "0.5", "Hệ số entropy c_{2}", "0.01"],
    ["Chuẩn gradient tối đa", "0.5", "Số episode", "800 (ablation 400)"],
    ["H / P", "64 / 128", "d / số lớp / số head", "64 / 2 / 4"],
    ["FFN / dropout", "128 / 0.1", "log σ khởi tạo", "−2"],
], [4.6, 3.2, 4.6, 3.6], key="ppo")

H2("3.8. Cài đặt phần mềm")
P("Hệ thống được viết bằng Python với PyTorch [@pytorch]; môi trường mô phỏng tự viết bằng NumPy, không dùng engine vật lý "
  "bên ngoài. Thu thập dữ liệu chạy trên CPU, bước cập nhật PPO chạy trên GPU, trọng số được đồng bộ sau mỗi lần cập "
  "nhật. Quá trình huấn luyện có thể dừng và chạy tiếp từ trạng thái đã lưu (trọng số, trạng thái Adam, nhật ký, trạng "
  "thái bộ sinh số ngẫu nhiên) mà cho kết quả trùng khớp với chạy liền. Các mô-đun chính: môi trường và PID "
  "(hpa/env.py), mạng (hpa/models.py), PPO (hpa/ppo.py), huấn luyện (train.py), đánh giá (evaluate.py), vẽ đường "
  "học và thống kê KL/clip (plot_logs.py, plot_stats.py), hiển thị 3D bằng PyBullet (visualize.py) và mẫu chương "
  "trình điều khiển off-board qua MAVSDK cho PX4 (sitl/offboard_mavsdk.py); chi tiết ở Phụ lục.")

# ================================================================ 4. THỰC NGHIỆM
H1("4. Thực nghiệm và kết quả")
H2("4.1. Thiết lập thực nghiệm")
P("Huấn luyện được thực hiện trên máy có GPU NVIDIA RTX 3050 6 GB, Python 3.11, PyTorch 2.11. Với HPA, một episode "
  "(thu thập 4000 bước và cập nhật) mất khoảng 32 s, nên 800 episode cần khoảng 7 giờ. Các phương pháp được so sánh: "
  "PID thuần, PPO-MLP (phần dư, mạng MLP) và HPA-PPO, cùng seed 0. Kịch bản kiểm tra dùng quỹ đạo tham chiếu và nhiễu "
  "ở mục 3.2, trạng thái đầu bằng 0, policy chạy tất định trong 20 s. Chỉ số đánh giá là RMSE và MAE của sai số góc "
  "(độ) trên toàn bộ 20 s, và trên đoạn 2–20 s để loại bỏ quá độ ban đầu. Mô hình vật lý, PID và kịch bản được chọn "
  "giống công bố [@hpa] để có thể đối chiếu ở mục 4.5.")

H2("4.2. Quá trình huấn luyện")
P("[[fig:fig4]] là đường reward của HPA-PPO và PPO-MLP (trung bình trượt 5 episode). Cả hai xuất phát từ khoảng −19 000 "
  "(gần mức của PID). HPA-PPO tăng nhanh và ổn định: trung bình trượt 10 episode đạt −11 146 ở episode 50, −4 751 ở "
  "episode 100, −2 954 ở episode 150 và −2 443 ở episode 200; phần lớn cải thiện xảy ra trong 100–150 episode đầu. "
  "PPO-MLP chững lại ở khoảng −8 000 đến −5 000 và dao động mạnh suốt quá trình. [[tab:train]] tổng hợp các chỉ số.")
FIGURE(os.path.join(RES, "fig4_reward.png"), "Reward theo episode của HPA-PPO và PPO-MLP (trung bình trượt 5 episode)", 13, key="fig4")
TABLE("Chỉ số huấn luyện (seed 0, 800 episode)", [
    ["Chỉ số", "PPO-MLP", "HPA-PPO"],
    ["Reward TB 200 episode cuối", "−5918 ± 996", "−2114 ± 531"],
    ["Reward tốt nhất (TB trượt 5 ep)", "−4181", "−1453"],
    ["Trung vị KL mỗi cập nhật", "0.454", "0.061"],
    ["Số episode có KL > 0.5", "372 / 800", "12 / 800"],
    ["Trung vị clip fraction", "0.54", "0.38"],
    ["Độ lệch chuẩn hành động σ (đầu → cuối)", "0.135 → 0.059", "0.134 → 0.049"],
], [7.0, 4.2, 4.2], key="train")
P("Theo [[tab:train]], reward trung bình 200 episode cuối của HPA-PPO tốt hơn PPO-MLP 64.3% (tính theo (R_{HPA} − R_{MLP}) "
  "/ |R_{MLP}|). Khác biệt về độ ổn định thể hiện rõ ở KL ([[fig:kl]]): với HPA-PPO, KL nằm quanh 0.05–0.1 và chỉ có vài "
  "đợt tăng vọt ngắn (rõ nhất quanh episode 500), sau mỗi đợt reward phục hồi ngay; với PPO-MLP, gần một nửa số lần "
  "cập nhật có KL vượt 0.5, tức chính sách thay đổi rất mạnh sau mỗi episode, phù hợp với đường reward dao động. "
  "Clip fraction của cả hai khá cao so với giá trị thường gặp. Một phần nguyên nhân là dropout: dữ liệu được thu thập "
  "ở chế độ đánh giá (tắt dropout) nhưng cập nhật ở chế độ huấn luyện (bật dropout), nên tỉ số ρ lệch khỏi 1 ngay từ "
  "trước bước gradient đầu tiên; trong một lần đo ở giai đoạn phát triển, khoảng 8% mẫu bị cắt chỉ vì nguyên nhân này. "
  "Độ lệch chuẩn hành động giảm đều từ 0.134 xuống 0.049, cho thấy policy chuyển dần từ khám phá sang khai thác.")
FIGURE(os.path.join(FIG, "kl_so_sanh.png"),
       "KL giữa chính sách trước và sau mỗi lần cập nhật (đường mảnh: từng episode; đường đậm: trung bình trượt 10 episode)", 13.5, key="kl")

H2("4.3. Đánh giá bám tư thế")
P("[[fig:fig7]] so sánh đáp ứng và sai số bám trong 10 s đầu của kịch bản kiểm tra; [[tab:rmse]] liệt kê RMSE và MAE. Sai số của "
  "PID dao động tuần hoàn với biên độ 1–2°, chậm pha so với tham chiếu. PPO-MLP giảm biên độ xuống khoảng 0.5–1° "
  "nhưng có nhiều gai nhọn, tức tín hiệu điều khiển kém trơn. HPA-PPO gần như phẳng sau quá độ ban đầu. Quá độ ở pitch "
  "(khoảng −8.7°) và yaw (khoảng −7.8°) xuất hiện ở mọi phương pháp vì tham chiếu tại t = 0 khác 0 trong khi hệ xuất "
  "phát từ 0; đây là giới hạn vật lý của bài toán chứ không phải lỗi của bộ điều khiển.")
FIGURE(os.path.join(RES, "fig7_tracking.png"),
       "(a) Đáp ứng bám tư thế; (b) sai số bám η − η_{d} của PID, PPO-MLP và HPA-PPO trong 10 s đầu", 16, key="fig7")
TABLE("RMSE và MAE của sai số tư thế (độ) trên kịch bản kiểm tra", [
    ["Phương pháp", "RMSE roll", "RMSE pitch", "RMSE yaw", "MAE roll", "MAE pitch", "MAE yaw"],
    ["PID", "0.789", "1.022", "1.194", "0.702", "0.850", "0.999"],
    ["PPO-MLP", "0.265", "0.499", "0.681", "0.161", "0.147", "0.312"],
    ["**HPA-PPO**", "**0.121**", "**0.467**", "**0.498**", "**0.036**", "**0.075**", "**0.092**"],
    ["Bỏ 2 s đầu: PID", "0.778", "0.907", "1.084", "0.697", "0.816", "0.967"],
    ["Bỏ 2 s đầu: PPO-MLP", "0.240", "0.138", "0.367", "0.153", "0.095", "0.237"],
    ["**Bỏ 2 s đầu: HPA-PPO**", "**0.030**", "**0.035**", "**0.039**", "**0.023**", "**0.029**", "**0.032**"],
], [4.4, 1.9, 1.9, 1.9, 1.9, 1.9, 1.9], size=10.5, key="rmse")
P("[[fig:metrics_bar]] biểu diễn trực quan RMSE và MAE trên toàn bộ 20 s. Ở cả ba kênh HPA-PPO có sai số nhỏ nhất; "
  "khoảng cách với PPO-MLP lớn nhất ở MAE và ở kênh roll, nhỏ nhất ở RMSE pitch, nơi quá độ ban đầu chiếm phần lớn "
  "sai số. Trên toàn bộ 20 s, HPA-PPO giảm RMSE so với PID 84.7% / 54.3% / 58.3% (roll/pitch/yaw). RMSE pitch và yaw của "
  "HPA-PPO bị chi phối bởi quá độ ban đầu; khi bỏ 2 s đầu, RMSE còn 0.03–0.04°, nhỏ hơn PID khoảng 26–28 lần và nhỏ hơn "
  "PPO-MLP 4–9 lần. Tổng reward của episode kiểm tra là −17 983 (PID), −4 558 (PPO-MLP) và −1 636 (HPA-PPO). Cần lưu "
  "ý rằng mức cải thiện so với PID phụ thuộc vào cách cài khâu D: nếu dùng dạng K_{d}ė, PID cho RMSE "
  "0.30/0.56/0.73°, nhưng HPA-PPO sau quá độ vẫn tốt hơn rõ rệt (0.03–0.04° so với 0.27–0.46°). So sánh giữa các "
  "phương pháp học tăng cường không bị ảnh hưởng vì dùng chung một PID nền.")
FIGURE(os.path.join(RES, "metrics_bar.png"), "RMSE và MAE (độ) của PID, PPO-MLP và HPA-PPO trên toàn bộ 20 s "
       "của kịch bản kiểm tra", 15.5, key="metrics_bar")

H2("4.4. Thí nghiệm loại bỏ PreProcNorm và mã hóa loại token")
P("Để đánh giá vai trò của hai khối, bốn cấu hình được huấn luyện 400 episode với cùng mọi thiết lập khác: (1) bỏ cả "
  "hai khối; (2) chỉ có mã hóa loại token; (3) chỉ có PreProcNorm; (4) đầy đủ. Bỏ PreProcNorm nghĩa là giữ lớp chiếu "
  "tuyến tính, bỏ LayerNorm và ReLU; việc loại bỏ áp dụng cho cả actor và critic. [[fig:fig5]] là đường reward, [[tab:abl]] sắp "
  "xếp reward trung bình episode 201–400 theo dạng 2 × 2.")
FIGURE(os.path.join(RES, "fig5_reward.png"),
       "Reward của bốn cấu hình ablation: (1) không có cả hai khối, (2) chỉ mã hóa loại token, (3) chỉ PreProcNorm, (4) đầy đủ", 13, key="fig5")
TABLE("Reward trung bình episode 201–400 của các cấu hình ablation (sai số chuẩn ước lượng theo khối 20 episode)", [
    ["", "Không mã hóa loại", "Có mã hóa loại", "Tác dụng của mã hóa loại"],
    ["Không PreProcNorm", "−2786 ± 61  (1)", "−3228 ± 107  (2)", "−442"],
    ["Có PreProcNorm", "−2733 ± 86  (3)", "−2498 ± 80  (4)", "+235"],
    ["Tác dụng của PreProcNorm", "+53", "+730", ""],
], [4.5, 3.8, 3.8, 3.9], key="abl")
P("Cấu hình đầy đủ cho reward cao nhất, tốt hơn các cấu hình 1, 2, 3 lần lượt 10.3%, 22.6% và 8.6%. Tuy nhiên tác dụng "
  "của hai khối không cộng dồn: PreProcNorm một mình gần như không khác cấu hình 1 (chênh 53, nhỏ hơn sai số chuẩn "
  "của hiệu khoảng 105, và thứ tự hai cấu hình đảo khi đổi cửa sổ tính), còn mã hóa loại token một mình lại kém hơn "
  "cấu hình 1. Mã hóa loại token chỉ có ích khi đã có PreProcNorm (+235), và PreProcNorm phát huy tác dụng lớn khi có "
  "mã hóa loại token (+730).")
P("Một giả thuyết giải thích được tương tác này dựa trên độ lớn các thành phần cộng vào token, đo trên các mô hình đã "
  "huấn luyện. Khi không có LayerNorm, phần tín hiệu thay đổi theo trạng thái trong token chỉ khoảng 0.2 (RMS mỗi phần "
  "tử), nhỏ hơn mã hóa vị trí (0.71) và mã hóa loại token (khoảng 0.9, do khởi tạo N(0, 1) và gần như không nhỏ đi khi "
  "học); thêm mã hóa loại token khi đó làm tín hiệu trạng thái bị lấn át. Khi có LayerNorm, tín hiệu trạng thái "
  "khoảng 0.6–0.7, ngang với hai thành phần kia, nên mã hóa loại token mới có ích. Mặt khác, do đầu vào đã được chuẩn "
  "hóa ở mục 3.4, vai trò cân bằng thang đo của PreProcNorm phần lớn đã được thực hiện trước, nên một mình nó ít tạo "
  "khác biệt. Kết luận này mới dựa trên một seed; sai số chuẩn ở [[tab:abl]] chỉ phản ánh nhiễu giữa các episode trong "
  "một lần chạy, chưa phản ánh sai khác giữa các seed.")

H2("4.5. Đối chiếu với công bố HPA-PPO")
P("Mục này đối chiếu hệ thống với kết quả công bố trong [@hpa]. Vì [@hpa] không công bố mã nguồn và trọng số κ, χ, ϖ của "
  "hàm thưởng, giá trị reward tuyệt đối không so trực tiếp được; việc so sánh dựa trên hình dạng đường cong, thứ tự "
  "giữa các phương pháp và độ lớn sai số. Số liệu của [@hpa] được đọc từ các hình trong bài nên chỉ là xấp xỉ.")
TABLE("Đối chiếu kết quả với công bố [@hpa]", [
    ["Nội dung", "Công bố [@hpa]", "Hệ thống trong đồ án", "Đánh giá"],
    ["Hội tụ của HPA-PPO", "sau khoảng 100 episode", "phần lớn cải thiện trong 100–150 episode", "Khớp"],
    ["PPO-MLP", "kém hơn, có đợt sụt sâu quanh episode 150", "kém hơn, dao động mạnh, không có đợt sụt sâu", "Khớp một phần"],
    ["Mức reward ban đầu", "khoảng −10 000", "khoảng −19 000", "Khác thang reward"],
    ["|Sai số| lớn nhất sau quá độ (2–10 s)", "PID 0.9–1.7°, PPO 1.0–1.6°, HPA ≈0.2°", "PID 1.2–1.9°, PPO 0.6–1.3°, HPA ≈0.1°", "Khớp định tính"],
    ["Ablation (đầy đủ hơn 1/2/3)", "+44.9% / +37.9% / +21.6%", "+10.3% / +22.6% / +8.6%", "Bản đầy đủ tốt nhất: khớp; mức chênh nhỏ hơn"],
    ["Ablation: từng khối riêng lẻ", "mỗi khối đều cải thiện", "không cộng dồn (mục 4.4)", "Không khớp"],
    ["So sánh DQN/DDPG/TD3/SAC", "HPA-PPO tốt nhất", "chưa thực hiện", "–"],
    ["SITL / HITL (PX4)", "có (RMSE HPA SITL 0.53/1.22/1.60°)", "mới có chương trình mẫu", "–"],
], [3.6, 4.1, 4.6, 3.3], size=10, key="cmp")
P("Để so sánh trực quan, [[fig:ss4]], [[fig:ss5]] và [[fig:ss7]] đặt kết quả của đồ án cạnh hình tương ứng của "
  "[@hpa]. Đường cong reward của [@hpa] được vẽ lại từ dữ liệu đồ họa vector trong tệp PDF của bài nên giữ đúng hình "
  "dạng; sai số bám của [@hpa] được số hóa từ ảnh Fig. 7(b) theo màu của từng cột điểm ảnh nên chỉ là xấp xỉ. Trục "
  "reward của hai bên có thang khác nhau vì [@hpa] không công bố trọng số hàm thưởng.")
FIGURE(os.path.join(FIG, "ss_fig4.png"), "Reward của HPA-PPO và PPO: (a) vẽ lại từ Fig. 4 của [@hpa]; (b) đồ án "
       "(trung bình trượt 5 episode)", 16, key="ss4")
P("Ở cả hai, HPA-PPO hội tụ trong khoảng 100–150 episode đầu rồi giữ ổn định đến hết quá trình. Khác biệt nằm ở "
  "PPO: trong [@hpa], PPO có một đợt sụt rất sâu (xuống khoảng −90 000 quanh episode 150), sau đó tiến sát HPA-PPO ở "
  "khoảng episode 350–450 rồi kém dần; trong đồ án, PPO không sụt sâu nhưng luôn cách xa HPA-PPO và dao động mạnh.")
FIGURE(os.path.join(FIG, "ss_fig5.png"), "Reward của bốn cấu hình ablation: (a) vẽ lại từ Fig. 5 của [@hpa]; (b) đồ án", 16, key="ss5")
P("Với ablation, hai bên giống nhau ở chỗ cấu hình 3 (chỉ PreProcNorm) tăng nhanh nhất ở giai đoạn đầu và cấu hình 4 "
  "(đầy đủ) cao nhất ở cuối. Khác nhau ở chỗ các cấu hình trong [@hpa] tách biệt rõ từ khoảng episode 150 và cấu hình 1 "
  "thấp nhất suốt quá trình, còn trong đồ án bốn đường gần như chồng lên nhau sau episode 150 và cấu hình 2 chậm nhất "
  "ở giai đoạn đầu (phân tích ở mục 4.4).")
FIGURE(os.path.join(FIG, "ss_fig7.png"), "Sai số bám η − η_{d} trong 10 s đầu: (a) số hóa từ Fig. 7(b) của [@hpa]; "
       "(b) đồ án. Hai cột dùng chung thang trục ở từng hàng", 16, key="ss7")
P("Về sai số bám, quá độ ban đầu của hai bên gần như trùng nhau (khoảng −9° ở pitch và −8° ở yaw), vì cùng tham chiếu "
  "và cùng trạng thái đầu. Sai số của PID có cùng chu kỳ và hình dạng, nhưng biên độ trong đồ án lớn hơn khoảng 20–30%, "
  "phù hợp với cách cài khâu D đã nêu ở mục 3.3. PPO trong [@hpa] có độ lệch âm kéo dài ở kênh roll, còn PPO của đồ án "
  "dao động quanh 0 với các gai ngắn. HPA-PPO ở cả hai bên đều gần như phẳng; sai số còn lại trong [@hpa] là một dao "
  "động trơn biên độ khoảng 0.2°, trong đồ án khoảng 0.1°. [[tab:ss_rmse]] định lượng các nhận xét này trên đoạn 2–10 s.")
TABLE("RMSE sai số tư thế (độ) trên đoạn 2–10 s: số hóa từ Fig. 7(b) của [@hpa] và của đồ án", [
    ["Phương pháp", "Công bố: roll", "pitch", "yaw", "Đồ án: roll", "pitch", "yaw"],
    ["PID", "0.61", "0.74", "0.93", "0.78", "0.91", "1.11"],
    ["PPO-MLP", "0.47", "0.57", "0.37", "0.26", "0.14", "0.39"],
    ["HPA-PPO", "0.14", "0.14", "0.15", "0.03", "0.03", "0.04"],
], [3.2, 2.2, 1.8, 1.8, 2.2, 1.8, 1.8], size=10.5, key="ss_rmse")
P("Với đồ án, HPA-PPO giảm RMSE so với PID khoảng 26–28 lần; với [@hpa], khoảng 4–6 lần. Một phần chênh lệch đến từ PID "
  "nền của đồ án yếu hơn, nhưng sai số tuyệt đối của HPA-PPO trong đồ án cũng nhỏ hơn. Do số liệu của [@hpa] là số hóa "
  "và mới có một seed ở đồ án, đây chỉ là so sánh định tính.")
P("Các điểm khác biệt chính trong cài đặt, đều do [@hpa] không nêu cụ thể hoặc do lựa chọn thiết kế của đồ án:")
BUL(["**Chuẩn hóa Δu, Δu̇** (mục 3.4): [@hpa] đưa các đặc trưng vào mạng mà không chuẩn hóa riêng, để PreProcNorm "
     "xử lý thang đo; đồ án chuẩn hóa hai đặc trưng này bằng hằng số. Hệ quả là thí nghiệm ablation ở đây đo vai trò "
     "của PreProcNorm khi đầu vào đã được chuẩn hóa, nên mức chênh nhỏ hơn và chỉ nên so thứ tự với [@hpa].",
     "**Khâu D của PID:** [@hpa] viết PID dạng K_{d}ė; đồ án dùng dạng khâu D trên tín hiệu đo. Biên độ sai số PID của đồ "
     "án gần với hình của [@hpa] hơn dạng K_{d}ė nhưng lớn hơn khoảng 20–30%. Mức cải thiện so với PID vì vậy bị phóng đại "
     "một phần; so sánh giữa các phương pháp học tăng cường không bị ảnh hưởng.",
     "**Thang reward:** [@hpa] không công bố κ, χ, ϖ. Nếu sai số tính theo độ với κ = 1, PID của đồ án cho khoảng −10 400, "
     "gần mức xuất phát −10 000 trong [@hpa]; đồ án vẫn báo cáo reward thật với κ = 100 trên radian.",
     "**Các chi tiết khác không được nêu trong [@hpa]:** giới hạn mô-men phần dư 5 N·m, log σ khởi tạo −2, hai phép chiếu "
     "PreProcNorm riêng, cách khởi tạo mã hóa loại token, và cách loại bỏ khối trong ablation."])

H2("4.6. Hạn chế")
BUL(["Mỗi cấu hình mới chạy một seed; kết luận về ablation cần thêm ít nhất hai seed.",
     "Chưa huấn luyện các thuật toán DQN, DDPG, TD3, SAC để so sánh (mã nguồn đã có).",
     "Policy được huấn luyện ở mức mô-men trên mô hình quay thuần túy; để chạy với PX4 (lệnh tốc độ góc) cần huấn "
     "luyện lại trên mô hình lệnh tốc độ góc. Chương trình mẫu cho PX4 đã xử lý đổi hệ vận tốc góc thân – Euler nhưng "
     "chưa được kiểm thử.",
     "Chỉ đánh giá trên một quỹ đạo tham chiếu cố định, chưa kiểm tra khả năng tổng quát với tham chiếu khác."])

# ================================================================ 5. KẾT LUẬN
H1("5. Kết luận")
P("Đồ án đã xây dựng hoàn chỉnh một hệ thống điều khiển bám tư thế quadrotor theo hướng học tăng cường phần dư: môi "
  "trường mô phỏng động lực học có nhiễu, bộ PID nền, mạng policy Transformer trên chuỗi lịch sử – xem trước và vòng "
  "huấn luyện PPO chạy trên GPU. Trên kịch bản kiểm tra, hệ thống giảm RMSE bám tư thế từ 0.79/1.02/1.19° của PID "
  "xuống 0.12/0.47/0.50°, và xuống 0.03–0.04° sau giai đoạn quá độ, tốt hơn rõ rệt so với PPO dùng mạng MLP cả về "
  "độ chính xác lẫn độ ổn định khi học (trung vị KL 0.06 so với 0.45).")
P("Về mặt thiết kế, hai đặc trưng sinh ra từ hành động (mô-men phần dư và đạo hàm của nó) được chuẩn hóa bằng hằng "
  "số cố định về đơn vị của hành động, cùng cỡ với các đặc trưng góc; phép chuẩn hóa không làm mất thông tin và được "
  "áp dụng thống nhất từ huấn luyện đến triển khai. Thí nghiệm ablation cho thấy PreProcNorm và mã hóa loại token bổ "
  "trợ lẫn nhau thay vì cộng dồn, với một giả thuyết dựa trên độ lớn các thành phần của token.")
P("Hướng phát triển: chạy thêm seed để kết luận chắc chắn về ablation và thử khởi tạo mã hóa loại token nhỏ hơn; huấn "
  "luyện và so sánh với DQN, DDPG, TD3, SAC; kiểm tra khả năng tổng quát với tham chiếu ngẫu nhiên; xây dựng môi "
  "trường lệnh tốc độ góc, huấn luyện lại và thử nghiệm với PX4 + Gazebo, sau đó trên phần cứng.")

# ================================================================ TÀI LIỆU THAM KHẢO
H1("Tài liệu tham khảo")
REFS = {
    'hpa': 'X. Li, B.-C. Zheng, W. Wang, and W. Zhang, "HPA-PPO: A history-preview and attention-enhanced PPO for quadrotor attitude tracking," *Applied Mathematics and Computation*, vol. 532, Art. no. 130236, 2027, doi: 10.1016/j.amc.2026.130236.',
    'ppo': 'J. Schulman, F. Wolski, P. Dhariwal, A. Radford, and O. Klimov, "Proximal policy optimization algorithms," arXiv:1707.06347, 2017.',
    'gae': 'J. Schulman, P. Moritz, S. Levine, M. Jordan, and P. Abbeel, "High-dimensional continuous control using generalized advantage estimation," in *Proc. ICLR*, 2016.',
    'vaswani': 'A. Vaswani et al., "Attention is all you need," in *Advances in Neural Information Processing Systems 30*, 2017.',
    'ln': 'J. L. Ba, J. R. Kiros, and G. E. Hinton, "Layer normalization," arXiv:1607.06450, 2016.',
    'astrom': 'K. J. Åström and T. Hägglund, *Advanced PID Control*. Research Triangle Park, NC, USA: ISA, 2006.',
    'bouab': 'S. Bouabdallah, A. Noth, and R. Siegwart, "PID vs LQ control techniques applied to an indoor micro quadrotor," in *Proc. IEEE/RSJ IROS*, 2004, pp. 2451–2456.',
    'koch': 'W. Koch, R. Mancuso, R. West, and A. Bestavros, "Reinforcement learning for UAV attitude control," *ACM Transactions on Cyber-Physical Systems*, vol. 3, no. 2, 2019.',
    'hwangbo': 'J. Hwangbo, I. Sa, R. Siegwart, and M. Hutter, "Control of a quadrotor with reinforcement learning," *IEEE Robotics and Automation Letters*, vol. 2, no. 4, pp. 2096–2103, 2017.',
    'johannink': 'T. Johannink et al., "Residual reinforcement learning for robot control," in *Proc. IEEE ICRA*, 2019, pp. 6023–6029.',
    'silver': 'T. Silver, K. Allen, J. Tenenbaum, and L. Kaelbling, "Residual policy learning," arXiv:1812.06298, 2018.',
    'tomizuka': 'M. Tomizuka, "Optimal continuous finite preview problem," *IEEE Transactions on Automatic Control*, vol. 20, no. 3, pp. 362–365, 1975.',
    'pytorch': 'A. Paszke et al., "PyTorch: An imperative style, high-performance deep learning library," in *Advances in Neural Information Processing Systems 32*, 2019.',
    'px4': 'L. Meier, D. Honegger, and M. Pollefeys, "PX4: A node-based multithreaded open source robotics framework for deeply embedded platforms," in *Proc. IEEE ICRA*, 2015, pp. 6235–6240.',
    'mnih': 'V. Mnih et al., "Human-level control through deep reinforcement learning," *Nature*, vol. 518, pp. 529–533, 2015.',
    'lillicrap': 'T. P. Lillicrap et al., "Continuous control with deep reinforcement learning," in *Proc. ICLR*, 2016.',
    'fujimoto': 'S. Fujimoto, H. van Hoof, and D. Meger, "Addressing function approximation error in actor-critic methods," in *Proc. ICML*, 2018.',
    'haarnoja': 'T. Haarnoja, A. Zhou, P. Abbeel, and S. Levine, "Soft actor-critic: Off-policy maximum entropy deep reinforcement learning with a stochastic actor," in *Proc. ICML*, 2018.',
    'sb3': 'A. Raffin, A. Hill, A. Gleave, A. Kanervisto, M. Ernestus, and N. Dormann, "Stable-Baselines3: Reliable reinforcement learning implementations," *Journal of Machine Learning Research*, vol. 22, no. 268, pp. 1–8, 2021.',
}
for k, i in sorted(CITE.items(), key=lambda t: t[1]):
    p = doc.add_paragraph(); runs(p, f"[{i}]\t" + REFS[k], size=12)
    pf = p.paragraph_format; pf.left_indent = Cm(1.0); pf.first_line_indent = Cm(-1.0)
    pf.tab_stops.add_tab_stop(Cm(1.0)); pf.space_after = Pt(2); pf.line_spacing = 1.15
    pf.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY

# ================================================================ PHỤ LỤC
page_break()
H1("Phụ lục")
P("**A. Cấu trúc mã nguồn**", first=0)
TABLE("Các mô-đun của hệ thống", [
    ["Tệp", "Chức năng"],
    ["hpa/env.py", "Mô hình động lực học, nhiễu, tham chiếu, PID, hàm thưởng, chuẩn hóa quan sát"],
    ["hpa/models.py", "PreProcNorm, mã hóa vị trí, mã hóa loại token, Transformer encoder, MLP, actor–critic"],
    ["hpa/ppo.py", "Thu thập dữ liệu, GAE, cập nhật PPO, vòng huấn luyện, lưu và chạy tiếp"],
    ["train.py", "Huấn luyện HPA-PPO, PPO-MLP và các cấu hình ablation"],
    ["evaluate.py", "Kịch bản kiểm tra, RMSE/MAE, đồ thị bám tư thế"],
    ["plot_logs.py, plot_stats.py", "Đường reward, thống kê KL và clip fraction từ nhật ký huấn luyện"],
    ["visualize.py, viz/", "Hiển thị 3D bằng PyBullet (chỉ hiển thị, không dùng cho vật lý)"],
    ["sitl/offboard_mavsdk.py", "Chương trình mẫu điều khiển off-board PX4 qua MAVSDK (chưa kiểm thử)"],
], [5.0, 11.0], size=10.5, key="modules")
P("**B. Lệnh chạy chính**", first=0)
for line in ["py -3.11 train.py --arch hpa --preset paper --seed 0 --out runs/hpa_paper_s0",
             "py -3.11 train.py --arch mlp --preset paper --seed 0 --out runs/ppo_paper_s0",
             "py -3.11 train.py --arch hpa --no-preprocnorm --no-type-enc --episodes 400 \\",
             "                 --out runs/abl_none_s0",
             "py -3.11 evaluate.py      (đánh giá, ghi results/paper)",
             "py -3.11 plot_logs.py     (đường reward)",
             "py -3.11 plot_stats.py    (KL, clip fraction)"]:
    p = doc.add_paragraph(); runs(p, line, size=10, font="Consolas")
    pf = p.paragraph_format; pf.left_indent = Cm(0.5); pf.space_after = Pt(0); pf.line_spacing = 1.1

doc.save(OUT)
missing = set(REFS) - set(CITE)
print("uncited refs:", missing)
print("saved", OUT, "figs", FIGN[0], "tables", TABN[0], "eqs", EQN[0])
