from pathlib import Path
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm, mm
from reportlab.platypus import (
    HRFlowable,
    Image as RLImage,
    KeepTogether,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)
from PIL import Image as PILImage

REPO = Path(r"c:\Users\Sahil\OneDrive\Desktop\PixelPlay27\root\dataset_PixelPlay27\agent_workdir\github_repo")
ASSETS = REPO / "assets"
OUT_PDF = REPO / "report" / "PixelPlay27_Report.pdf"

TEAL = colors.HexColor("#1B998B")
DARK = colors.HexColor("#1D2D35")
SLATE = colors.HexColor("#4A5D68")
LIGHT_BG = colors.HexColor("#F3F7F9")
BORDER = colors.HexColor("#CBD5DC")
ACCENT_RED = colors.HexColor("#C85A3F")


def fit_img(path: Path, max_w_cm: float, max_h_cm: float):
    with PILImage.open(path) as im:
        iw, ih = im.size
    ratio = min((max_w_cm * cm) / iw, (max_h_cm * cm) / ih)
    return RLImage(str(path), width=iw * ratio, height=ih * ratio)


def header_footer(canvas, doc):
    canvas.saveState()
    w, h = A4
    if doc.page > 1:
        canvas.setStrokeColor(BORDER)
        canvas.setLineWidth(0.6)
        canvas.line(1.8 * cm, h - 1.35 * cm, w - 1.8 * cm, h - 1.35 * cm)
        canvas.setFont("Helvetica", 7.8)
        canvas.setFillColor(SLATE)
        canvas.drawString(1.8 * cm, h - 1.15 * cm, "PixelPlay '27 — Leonida Blackout | Technical Report")
        canvas.drawRightString(w - 1.8 * cm, h - 1.15 * cm, "Final Model: V4 Restormer (LB 0.84588)")
    canvas.setFont("Helvetica", 7.8)
    canvas.setFillColor(SLATE)
    canvas.drawCentredString(w / 2, 1.0 * cm, f"Page {doc.page}")
    canvas.restoreState()


def build_pdf():
    OUT_PDF.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(
        str(OUT_PDF),
        pagesize=A4,
        leftMargin=1.8 * cm,
        rightMargin=1.8 * cm,
        topMargin=1.7 * cm,
        bottomMargin=1.55 * cm,
        title="PixelPlay '27 Technical Report — V4 Restormer",
        author="Sahil",
    )

    styles = getSampleStyleSheet()
    title_s = ParagraphStyle("TitleS", parent=styles["Title"], fontName="Helvetica-Bold", fontSize=22, leading=26, textColor=DARK, alignment=TA_LEFT, spaceAfter=6)
    sub_s = ParagraphStyle("SubS", parent=styles["Normal"], fontName="Helvetica", fontSize=11, leading=15, textColor=SLATE, spaceAfter=10)
    h1_s = ParagraphStyle("H1S", parent=styles["Heading1"], fontName="Helvetica-Bold", fontSize=13, leading=16, textColor=DARK, spaceBefore=12, spaceAfter=5)
    h2_s = ParagraphStyle("H2S", parent=styles["Heading2"], fontName="Helvetica-Bold", fontSize=10.5, leading=13, textColor=TEAL, spaceBefore=8, spaceAfter=3)
    # Page 1: Tighten font slightly so Figure 1 fits cleanly without spilling
    body_s = ParagraphStyle("BodyS", parent=styles["Normal"], fontName="Helvetica", fontSize=8.7, leading=11.9, textColor=colors.HexColor("#222C32"), alignment=TA_JUSTIFY, spaceAfter=3.5)
    bullet_s = ParagraphStyle("BulletS", parent=body_s, leftIndent=14, firstLineIndent=-8, spaceAfter=3)
    cap_s = ParagraphStyle("CapS", parent=styles["Normal"], fontName="Helvetica-Oblique", fontSize=8.0, leading=10.5, textColor=SLATE, alignment=TA_CENTER, spaceBefore=2, spaceAfter=8)
    code_s = ParagraphStyle("CodeS", parent=styles["Normal"], fontName="Courier", fontSize=8.0, leading=11, textColor=DARK, backColor=LIGHT_BG, borderPadding=6, spaceAfter=6)

    # Tighten Page 1 slightly so Figure 1 fits on Page 1 cleanly
    title_s.fontSize = 20
    title_s.leading = 23.5
    title_s.spaceAfter = 4
    sub_s.fontSize = 10.2
    sub_s.spaceAfter = 6
    h1_s.spaceBefore = 9
    h1_s.spaceAfter = 4
    body_s.fontSize = 8.9
    body_s.leading = 12.4
    body_s.spaceAfter = 4
    bullet_s.spaceAfter = 2.2
    story = []

    # --- Banner / Title ---
    banner_tbl = Table(
        [[Paragraph("<font color='white' size='9'><b>VLG PIXELPLAY '27 · LEONIDA BLACKOUT · TECHNICAL REPORT</b></font>", body_s)]],
        colWidths=[17.4 * cm],
    )
    banner_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), TEAL),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ("LEFTPADDING", (0, 0), (-1, -1), 10),
    ]))
    story.append(banner_tbl)
    story.append(Spacer(1, 5))

    story.append(Paragraph("Satellite Image Restoration Under Severe Train–Test Domain Shift", title_s))
    story.append(Paragraph("Physics-Matched Synthetic Training, Blind FFT Notch Filtering, and 5-Channel Restormer", sub_s))
    story.append(HRFlowable(width="100%", thickness=1.2, color=TEAL, spaceAfter=6))

    # Executive Summary Cards
    kpi_data = [[
        Paragraph("<font size='7.5' color='#4A5D68'>FINAL PUBLIC LB</font><br/><font size='15' color='#1B998B'><b>0.84588</b></font>", ParagraphStyle("K", alignment=TA_CENTER, leading=16)),
        Paragraph("<font size='7.5' color='#4A5D68'>GAIN OVER V1 BASELINE</font><br/><font size='15' color='#1D2D35'><b>+0.03988</b></font>", ParagraphStyle("K", alignment=TA_CENTER, leading=16)),
        Paragraph("<font size='7.5' color='#4A5D68'>REAL VAL (400 TILES)</font><br/><font size='15' color='#1D2D35'><b>0.92267</b></font>", ParagraphStyle("K", alignment=TA_CENTER, leading=16)),
        Paragraph("<font size='7.5' color='#4A5D68'>FINAL ARCHITECTURE</font><br/><font size='11' color='#1D2D35'><b>Restormer (5-ch)</b></font>", ParagraphStyle("K", alignment=TA_CENTER, leading=16)),
    ]]
    kpi_tbl = Table(kpi_data, colWidths=[4.35 * cm] * 4)
    kpi_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), LIGHT_BG),
        ("BOX", (0, 0), (-1, -1), 0.7, BORDER),
        ("INNERGRID", (0, 0), (-1, -1), 0.5, BORDER),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
    ]))
    story.append(kpi_tbl)
    story.append(Spacer(1, 4))

    # Section 1: Problem Formulation
    story.append(Paragraph("1. Problem Statement &amp; Evaluation Metric", h1_s))
    story.append(Paragraph(
        "PixelPlay '27 tasks participants with restoring corrupted 128×128 RGB satellite tiles (<i>train/stage2/</i>) back to their "
        "aligned clean references (<i>train/stage1/</i>). The dataset provides 4,000 matched training pairs and 3,000 unlabelled test tiles "
        "(1,000 Public Leaderboard, 2,000 Private Leaderboard). Every tile is verified 128×128 RGB with zero missing IDs. "
        "We use a fixed seed-42 90/10 split (3,600 train / 400 validation tiles) reused across all experiments.", body_s
    ))
    story.append(Paragraph(
        "<b>Competition Metric:</b>  Score = 0.60 × FSIMc + 0.40 × MS-SSIM<sub>4-scale RGB</sub>   "
        "(raw corrupted validation baseline = <b>0.78019</b>). "
        "FSIMc weights phase congruency and Scharr gradient magnitude with I/Q chrominance similarity, rewarding crisp edge alignment "
        "and accurate color fidelity. Submissions encode each restored lossless 128×128 RGB PNG as single-line Base64 under <i>image_id,image_b64</i>.", body_s
    ))

    # Section 2: Domain Shift Analysis
    story.append(Paragraph("2. Key Discovery: Train–Test Domain Shift Audit", h1_s))
    story.append(Paragraph(
        "Our first baseline (V1, NAFNet-SIDD-width32 trained on raw <i>stage2 → stage1</i> pairs) achieved <b>0.90005</b> on local validation "
        "yet scored only <b>0.80600</b> on the Public Leaderboard — a <b>-0.09405</b> generalization gap. Rather than blindly scaling model capacity, "
        "we audited pixel, frequency, and edge statistics across <i>stage1</i> (clean), <i>stage2</i> (train input), and <i>test</i>:", body_s
    ))

    dom_rows = [
        ["Split (N=300 tiles)", "Mean RGB", "B − R Cast", "p5 / p95", "HSV Sat", "Lap Var", "Scharr Grad"],
        ["STAGE1 (Clean target)", "[101.6, 98.9, 75.4]", "-26.2", "44.0 / 155.0", "76.8", "398.9", "6.60"],
        ["STAGE2 (Train input)", "[110.1, 109.5, 93.3]", "-16.8", "54.0 / 163.0", "56.5", "1929.4", "6.63"],
        ["TEST_PUB (Test input)", "[123.5, 121.9, 117.9]", "-5.6", "61.0 / 180.0", "41.3", "4267.8", "10.87"],
        ["V4 Restormer (on TEST)", "[103.9, 96.9, 77.1]", "-26.8", "46.0 / 153.0", "73.0", "72.5", "4.97"],
    ]
    dom_tbl = Table(dom_rows, colWidths=[3.8 * cm, 3.0 * cm, 1.9 * cm, 2.3 * cm, 1.8 * cm, 1.8 * cm, 2.0 * cm])
    dom_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), DARK),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 7.7),
        ("ALIGN", (1, 0), (-1, -1), "CENTER"),
        ("ALIGN", (0, 0), (0, -1), "LEFT"),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT_BG]),
        ("BACKGROUND", (0, 4), (-1, 4), colors.HexColor("#E6F4F1")),
        ("FONTNAME", (0, 4), (-1, 4), "Helvetica-Bold"),
        ("GRID", (0, 0), (-1, -1), 0.4, BORDER),
        ("TOPPADDING", (0, 0), (-1, -1), 2.8),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2.8),
    ]))
    story.append(dom_tbl)
    story.append(Spacer(1, 6))

    story.append(Paragraph("• <b>Harsher cool-blue linear haze:</b> Test tiles show much flatter contrast (sat 41.3 vs. 56.5 train, 76.8 clean) and a strong blue shift (B−R = −5.6 vs. −26.2 clean). Note how V4 Restormer recovers B−R = <b>−26.8</b> and p5/p95 = <b>46 / 153</b>, matching clean targets closely.", bullet_s))
    story.append(Paragraph("• <b>Post-line blue-tinted veil:</b> Dead black rows/columns in test are lifted above zero (~[12, 13, 14]), defeating naive exact-0 detection thresholds.", bullet_s))
    story.append(Paragraph("• <b>2.7× higher moiré frequency:</b> Test tiles carry strong periodic waves around radial frequency r ≈ 36.6 (86% of tiles with SNR &gt; 8), compared to r ≈ 13.4 in <i>stage2</i>.", bullet_s))
    story.append(Paragraph("• <b>Anisotropic blur, CA &amp; mild JPEG:</b> Directional blur, per-tile R/B chromatic aberration (±3.2 px), and mild JPEG (Q ≈ 72–90, blockiness ~1.12). High raw Laplacian variance in <i>stage2/test</i> reflects moiré and impulse noise rather than true edges.", bullet_s))

    story.append(Spacer(1, 2))
    story.append(fit_img(ASSETS / "domain_shift_stats.png", 14.8, 4.3))
    story.append(Paragraph("Figure 1: Measured color washout (HSV saturation), cool-blue cast (B−R), and Scharr gradient across 300 tiles per split.", cap_s))

    # Page 2: Methodology
    story.append(PageBreak())
    story.append(Paragraph("3. Final Architecture &amp; Pipeline (V4 Restormer)", h1_s))
    story.append(Paragraph(
        "To solve the domain shift cleanly without hallucinating structures, we combined deterministic signal-processing pre-cleaning, "
        "physics-matched synthetic degradation training, and a pretrained Transformer restoration backbone (<b>Restormer</b>, Zamir et al., CVPR 2022).", body_s
    ))

    story.append(Paragraph("3.1 Deterministic Stage-1 Cleaning &amp; 5-Channel Input", h2_s))
    story.append(Paragraph(
        "Every tile (train, val, and test) passes through identical deterministic pre-cleaning before entering the network:", body_s
    ))
    story.append(Paragraph("1. <b>Dead Row / Column Detection &amp; Interpolation:</b> Computes per-row and per-column luma medians; flags rows/cols deviating from their 4-neighbor median by &gt; 0.12 (<i>LINE_DIFF_THRESH</i>) and interpolates from adjacent healthy lines. Outputs binary <i>line_mask</i>.", bullet_s))
    story.append(Paragraph("2. <b>Impulse (Salt &amp; Pepper) Prefill:</b> Uses widened extreme thresholds (&lt;0.14 or &gt;0.86) to catch veil-lifted dead pixels alongside general median deviations (&gt;0.35), replacing flagged pixels with a 3×3 median filter. Outputs binary <i>impulse_mask</i>.", bullet_s))
    story.append(Paragraph("3. <b>Blind FFT Gaussian Notch Filter:</b> Computes 2D FFT on a high-pass luma residual; detects up to 4 symmetric high-frequency moiré peak pairs with radial distance r ≥ 18 and SNR ≥ 12.0, applying smooth Gaussian notches (σ = 2.0, 90% attenuation) to produce cleaned <i>skip_rgb</i>.", bullet_s))
    story.append(Paragraph("The network receives <b>[skip_rgb (3ch), impulse_mask (1ch), line_mask (1ch)]</b> at full 128×128 resolution and predicts a residual added to <i>skip_rgb</i>, clamped to [0, 1].", body_s))

    story.append(Paragraph("3.2 Restormer Backbone &amp; AMP Numerical Stability", h2_s))
    story.append(Paragraph(
        "We use pure-PyTorch <b>Restormer</b> (<i>dim=48, num_blocks=[4,6,6,8], refinement=4, heads=[1,2,4,8], BiasFree LayerNorm</i>, "
        "<b>26,112,532 parameters</b>), initialized from official <i>real_denoising.pth</i> weights (<b>406/406 matched tensors</b>; channels 3–4 zero-initialized "
        "in <i>patch_embed.proj.weight</i> so initial behavior equals the pretrained 3-channel denoiser). Unlike standard spatial self-attention, Restormer's "
        "MDTA computes attention across channels, giving global receptive field for haze and moiré removal with linear spatial cost.", body_s
    ))
    story.append(Paragraph(
        "<b>Critical Engineering Fix (AMP Stability):</b> Mixed-precision FP16 training frequently produced NaN losses in both NAFNet and Restormer. "
        "By casting variance/normalization inside <i>BiasFree_LayerNorm</i>, L2-normalization and softmax inside <i>Attention</i>, and the entire "
        "loss computation to FP32, we ran V4 cleanly under <i>AMP=True</i> on Kaggle T4×2 with zero NaNs and 2× lower VRAM (with <i>batch_size=8</i> "
        "to stay safely under T4's 14.56 GiB limit).", body_s
    ))

    story.append(Paragraph("3.3 Physics-Matched Synthetic Degradation Pipeline", h2_s))
    story.append(Paragraph(
        "Per competition rules, synthetic corruptions are derived solely from <i>train/stage1/</i> clean images. Training mixes real <i>stage2</i> pairs (35%), "
        "hard test-matched synthetic pairs (50%), and moderate synthetic pairs (15%), plus D4 dihedral flips/rotations and CutBlur (20%). "
        "Each synthetic tile applies: (1) isotropic Gaussian or anisotropic motion blur, (2) diagonal linear cool-blue haze (α ∈ [0.56, 0.86]), "
        "(3) R/B chromatic aberration (±3.2 px), (4) 1–2 wave high-frequency moiré (f ∈ [16, 54]) + band stripes with mild BSRGAN-style order randomization, "
        "(5) Gaussian sensor noise, (6) dead white/black lines &amp; S&amp;P dots, (7) post-line blue veil (α ∈ [0.84, 0.97]), and (8) mild JPEG (Q ∈ [72, 90]).", body_s
    ))

    story.append(Paragraph("3.4 Metric-Aligned Loss &amp; Inference", h2_s))
    story.append(Spacer(1, 3))
    loss_tbl = Table(
        [[Paragraph("<font name='Courier' size='8.0' color='#1D2D35'>L<sub>V4</sub> = 0.20·Charbonnier(ε=10<sup>−3</sup>) + 0.35·(1 − MS-SSIM<sub>4</sub>) + 0.15·Scharr_L1 + 0.10·FocalFrequencyLoss(α=1.0)</font>", ParagraphStyle("LT", leading=12, alignment=TA_CENTER))]],
        colWidths=[17.4 * cm],
    )
    loss_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), LIGHT_BG),
        ("BOX", (0, 0), (-1, -1), 0.6, BORDER),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
    ]))
    story.append(loss_tbl)
    story.append(Spacer(1, 5))
    story.append(Paragraph(
        "Focal Frequency Loss (Jiang et al., ICCV 2021) penalizes hard Fourier frequency errors directly, suppressing residual moiré while "
        "sharpening edges for FSIMc phase congruency. Trained for 40 epochs with AdamW (lr=1e−4, weight_decay=1e−4, 1-epoch warmup + cosine decay, "
        "gradient clipping 1.0, EMA decay 0.995). At inference, we apply <b>D4 8× Test-Time Augmentation</b> (2 flips × 4 rotations averaged).", body_s
    ))

    # Page 3: Experiments & Diagnostic Results
    story.append(PageBreak())
    story.append(Paragraph("4. Experiments, Model Progression &amp; Failures", h1_s))

    prog_rows = [
        ["Version", "Model & Key Design", "REAL_VAL\n(400)", "SYNTH_VAL\n(200)", "Public LB\n(1,000)", "Status / Takeaway"],
        ["Raw", "Unchanged stage2 input", "0.78019", "—", "—", "Baseline floor"],
        ["V1", "NAFNet-SIDD-w32 (3-ch raw, 96×96, 30 ep)", "0.90005", "—", "0.80600", "Severe domain shift gap"],
        ["V2", "NAFNet-GoPro-w32 + Scharr_L1 (FP32)", "0.87745", "—", "0.80600", "Worse than V1; ENS picked V1"],
        ["V3", "NAFNet-SIDD-w32 5-ch warm-start", "0.89121*", "0.81238*", "—", "Smoke test only (*ep 1)"],
        ["V4 (FINAL)", "Restormer-5ch + Notch + Synth + D4 TTA", "0.92267", "0.91876", "0.84588", "BEST (+0.03988 LB vs V1)"],
        ["V1+V4", "Naive 50/50 CSV pixel average", "—", "—", "0.83358", "Hurt by V1 haze/blur bias"],
        ["V5", "NAFNet-SIDD-w64 + Direct FSIMc (FP32)", "0.92152", "0.90821", "0.83995", "4-px grid artifact (see Fig. 4)"],
        ["V4+V5 ENS", "Freq-band (w_low=0.25, w_high=1.0)", "0.92302", "0.90915", "0.84459", "Inherited V5's 4-px grid"],
    ]
    prog_tbl = Table(prog_rows, colWidths=[1.8 * cm, 6.0 * cm, 1.65 * cm, 1.75 * cm, 1.65 * cm, 4.55 * cm])
    prog_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), DARK),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 7.5),
        ("ALIGN", (2, 0), (4, -1), "CENTER"),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT_BG]),
        ("BACKGROUND", (0, 5), (-1, 5), colors.HexColor("#E6F4F1")),
        ("FONTNAME", (0, 5), (-1, 5), "Helvetica-Bold"),
        ("GRID", (0, 0), (-1, -1), 0.4, BORDER),
        ("TOPPADDING", (0, 0), (-1, -1), 2.8),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2.8),
    ]))
    story.append(prog_tbl)
    story.append(Spacer(1, 8))

    story.append(fit_img(ASSETS / "progression_chart.png", 17.0, 7.6))
    story.append(Paragraph("Figure 2: Full experiment progression comparing local validation (400 tiles) and Kaggle Public LB (1,000 test tiles).", cap_s))

    story.append(fit_img(ASSETS / "v4_training_curve.png", 17.2, 6.7))
    story.append(Paragraph("Figure 3: V4 Restormer training loss and cosine LR schedule (left); validation convergence comparing V2, V4, and V5 (right). V4 converges smoothly with zero overfitting, peaking at real_val=0.9208 (logged) / synth_test_val=0.9174.", cap_s))

    # Page 4: Visual Results + Diagnostic Proof
    story.append(PageBreak())
    story.append(Paragraph("5. Diagnostic Analysis: Why V4 Beat V5 on Real Test Data", h1_s))
    story.append(Paragraph(
        "A key lesson from this competition was never trusting synthetic validation blindly. <b>V5 (NAFNet-SIDD-width64, 116M params)</b> "
        "trained with direct differentiable FSIMc loss appeared stronger on <i>SYNTH_VAL</i> (0.9082 vs. V4's 0.9021 in the same script), "
        "yet dropped <b>-0.00593</b> on the real Public LB (0.83995 vs. 0.84588). Visual inspection and 2D FFT spectral averaging across 200 test "
        "outputs exposed the exact cause: <b>a faint 4-pixel periodic checkerboard/grid artifact</b> in flat regions with <b>4.7× stronger energy</b> "
        "at spatial frequencies (±32, 0) and (0, ±32) cycles/tile (128 / 32 = 4 px), driven by <i>PixelShuffle</i> interacting with high-frequency "
        "gradient maximization. Because the V4+V5 frequency-band ensemble set <i>w_high_v5 = 1.0</i>, it inherited this grid and scored 0.84459.", body_s
    ))
    story.append(fit_img(ASSETS / "v4_vs_v5_fft_grid.png", 17.2, 10.6))
    story.append(Paragraph("Figure 4: Visual zoom on test_0050 (left), mean 2D FFT log-spectrum across 200 test tiles (center), horizontal center slice at dy=0 (top right), and excess FFT energy V5 − V4 (bottom right). V4 Restormer exhibits zero periodic grid artifacts.", cap_s))

    story.append(Paragraph("6. Submission Verification &amp; Reproducibility", h1_s))
    story.append(Paragraph("• <b>Format &amp; integrity:</b> <i>submission_v4.csv</i> (80.2 MB) verified by <i>validate_submission.py</i>: exact header <i>image_id,image_b64</i>, 3,000 unique IDs matching <i>sample_submission.csv</i> in identical order, zero NaNs/prefixes, and 3,000/3,000 lossless 128×128 RGB PNG decodes.", bullet_s))
    story.append(Paragraph("• <b>Checkpoints &amp; code:</b> Trained on Kaggle GPU T4×2 (~7.9 hrs for 40 epochs + D4 8× TTA inference). Final weights <i>best_restormer.pt</i> (99.8 MB) and full reproduction scripts are linked via our public GitHub repository and checkpoint host.", bullet_s))

    # Page 5: Qualitative Visual Results
    story.append(PageBreak())
    story.append(Paragraph("7. Qualitative Results on Public Test Tiles", h1_s))
    story.append(Paragraph(
        "Representative test outputs comparing the raw corrupted input (left), our deterministic Stage-1 prefill + blind FFT notch (center), "
        "and the final V4 Restormer output with D4 8× TTA (right). Notice clean removal of white/black dead lines (<i>test_0007, test_0050, test_0500, test_0999</i>), "
        "heavy cool-blue haze, RGB chromatic aberration, high-frequency moiré patterns, and anisotropic blur while preserving true roads, fields, and coastlines.", body_s
    ))
    story.append(fit_img(ASSETS / "before_after_v4.png", 12.2, 22.0))
    story.append(Paragraph("Figure 5: Qualitative restoration results across six public test tiles (test_0000, test_0007, test_0050, test_0100, test_0500, test_0999).", cap_s))

    doc.build(story, onFirstPage=header_footer, onLaterPages=header_footer)
    print(f"Built PDF report: {OUT_PDF} ({OUT_PDF.stat().st_size / (1024*1024):.2f} MB)")


if __name__ == "__main__":
    build_pdf()
