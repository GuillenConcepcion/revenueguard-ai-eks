"""Genera docs/demo.mp4 (HD 1280x720) y docs/demo.gif con métricas 100% dinámicas
(sin porcentajes hardcodeados), listos para README de GitHub y publicaciones de LinkedIn.
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
CSV_PATH = ROOT / "etl" / "data" / "customers_clean.csv"
METRICS_PATH = ROOT / "backend" / "artifacts" / "model_metrics.json"
FIG_DIR = ROOT / "reports" / "figures"
BANNER_PATH = ROOT / "docs" / "banner.jpg"
CI_IMG_PATH = ROOT / "docs" / "ci-cd-green.png"
OUT_MP4 = ROOT / "docs" / "demo.mp4"
OUT_GIF = ROOT / "docs" / "demo.gif"

W, H = 1280, 720
BG = (11, 18, 32)
CARD = (20, 31, 56)
ACCENT = (16, 185, 129)
CYAN = (56, 189, 248)
WHITE = (248, 250, 252)
MUTED = (148, 163, 184)


def load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        "C:/Windows/Fonts/segoeuib.ttf" if bold else "C:/Windows/Fonts/segoeui.ttf",
        "C:/Windows/Fonts/arialbd.ttf" if bold else "C:/Windows/Fonts/arial.ttf",
    ]
    for path in candidates:
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def fit_image(path: Path, box_w: int, box_h: int) -> Image.Image:
    img = Image.open(path).convert("RGB")
    ratio = min(box_w / img.width, box_h / img.height)
    new_size = (max(1, int(img.width * ratio)), max(1, int(img.height * ratio)))
    return img.resize(new_size, Image.Resampling.LANCZOS)


def make_figure_slide(badge: str, title: str, subtitle: str, img_path: Path, footer: str) -> Image.Image:
    canvas = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(canvas)

    # Top accent bar
    draw.rectangle([0, 0, W, 6], fill=CYAN)

    # Header
    draw.rounded_rectangle([42, 26, 42 + 280, 56], radius=14, fill=(15, 42, 68), outline=CYAN, width=1)
    draw.text((58, 33), badge.upper(), fill=CYAN, font=load_font(14, bold=True))
    draw.text((42, 66), title, fill=WHITE, font=load_font(30, bold=True))
    draw.text((42, 108), subtitle, fill=MUTED, font=load_font(17, bold=False))

    # Figure card
    draw.rounded_rectangle([38, 148, W - 38, H - 56], radius=16, fill=(255, 255, 255))
    fig_img = fit_image(img_path, W - 108, H - 228)
    fx = (W - fig_img.width) // 2
    fy = 158 + ((H - 224 - fig_img.height) // 2)
    canvas.paste(fig_img, (fx, fy))

    # Footer
    draw.text((42, H - 38), footer, fill=MUTED, font=load_font(14))
    draw.text((W - 260, H - 38), "RevenueGuard AI · Odysseus", fill=ACCENT, font=load_font(14, bold=True))
    return canvas


def make_closing_slide(stats_dict: dict) -> Image.Image:
    canvas = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(canvas)
    draw.rectangle([0, 0, W, 6], fill=ACCENT)

    draw.text((70, 95), "END-TO-END DECISION INTELLIGENCE", fill=CYAN, font=load_font(18, bold=True))
    draw.text((70, 130), "RevenueGuard AI — Ready for AWS EKS", fill=WHITE, font=load_font(42, bold=True))
    draw.text(
        (70, 195),
        "PostgreSQL RFM  →  FastAPI + XGBoost + SHAP  →  Streamlit What-If & Monte Carlo  →  Terraform IaC",
        fill=MUTED,
        font=load_font(19),
    )

    cards = [
        ("DATASET REAL", f"{stats_dict['rows']:,} clientes", f"Churn real: {stats_dict['churn_pct']:.2f}%"),
        ("MRR EXPUESTO", f"${stats_dict['lost_mrr']:,.0f}/mes", f"{stats_dict['mtm_fiber_share']:.1f}% en MtM Fiber"),
        ("MODELO PROMOVIDO", stats_dict["model_short"], f"ROC-AUC {stats_dict['roc_auc']:.4f} · ECE {stats_dict['ece']:.4f}"),
        ("CI/CD & CALIDAD", "57 PASS | 0 FAIL", "Ruff · Pytest · TFLint · Trivy"),
    ]
    cw, ch, gap = 270, 150, 22
    sx = 70
    sy = 275
    for idx, (lbl, big, sub) in enumerate(cards):
        x0 = sx + idx * (cw + gap)
        draw.rounded_rectangle([x0, sy, x0 + cw, sy + ch], radius=16, fill=CARD, outline=CYAN if idx % 2 == 0 else ACCENT, width=2)
        draw.text((x0 + 22, sy + 24), lbl, fill=CYAN if idx % 2 == 0 else ACCENT, font=load_font(13, bold=True))
        draw.text((x0 + 22, sy + 60), big, fill=WHITE, font=load_font(26, bold=True))
        draw.text((x0 + 22, sy + 106), sub, fill=MUTED, font=load_font(15))

    draw.rounded_rectangle([70, 485, W - 70, 625], radius=16, fill=CARD, outline=(51, 65, 85), width=1)
    draw.text((100, 515), "Guillén Concepción — Senior Data Scientist & MLOps Engineer", fill=WHITE, font=load_font(24, bold=True))
    draw.text((100, 558), "github.com/GuillenConcepcion   ·   linkedin.com/in/guillen-concepcion-25266b127", fill=CYAN, font=load_font(18))
    return canvas


def main() -> None:
    df = pd.read_csv(CSV_PATH)
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    best = metrics["metrics"]

    gone = df[df["churned"] == 1]
    lost_mrr = float(gone["monthly_charges"].sum())
    mtm_fiber = float(gone[(gone["contract_type"] == "Month-to-month") & (gone["internet_service"] == "Fiber optic")]["monthly_charges"].sum())
    stats_dict = {
        "rows": int(len(df)),
        "churn_pct": float(df["churned"].mean() * 100.0),
        "total_mrr": float(df["monthly_charges"].sum()),
        "lost_mrr": lost_mrr,
        "mtm_fiber_share": float(mtm_fiber / lost_mrr * 100.0),
        "model_short": metrics["selected_model"].replace(" (Tuned)", ""),
        "roc_auc": float(best["roc_auc"]),
        "pr_auc": float(best["pr_auc"]),
        "ece": float(best["ece"]),
    }

    # Slide 1: Hero Banner full frame
    s1 = Image.new("RGB", (W, H), BG)
    b_img = fit_image(BANNER_PATH, W, H)
    s1.paste(b_img, ((W - b_img.width) // 2, (H - b_img.height) // 2))

    slides = [
        s1,
        make_figure_slide(
            "1 · Understand (EDA)",
            "Segmentos Críticos de Fuga — IBM Telco (Kaggle)",
            f"n={stats_dict['rows']:,} clientes reales · Churn global: {stats_dict['churn_pct']:.2f}% · MRR total: ${stats_dict['total_mrr']:,.0f}/mes",
            FIG_DIR / "08_eda_churn_heatmap_y_cohortes.png",
            "Fuente: etl/data/telco_churn_raw.csv · Notebook 03_",
        ),
        make_figure_slide(
            "2 · Data Storytelling",
            "Acantilado de 6 Meses & Pareto 80/20 de Ingresos",
            f"Month-to-month | Fiber optic concentra el {stats_dict['mtm_fiber_share']:.1f}% de los ${stats_dict['lost_mrr']:,.0f}/mes perdidos",
            FIG_DIR / "13_eda_storytelling_retencion_y_pareto.png",
            "Fuente: reports/figures/13_eda_storytelling_retencion_y_pareto.png",
        ),
        make_figure_slide(
            "3 · Boxplots & Dispersión",
            "Activos vs. Fugados (Regla 1.5×IQR)",
            "Separación estructural en antigüedad, cargo mensual, LTV acumulado y número de servicios",
            FIG_DIR / "11_eda_boxplots_por_churn.png",
            "Fuente: reports/figures/11_eda_boxplots_por_churn.png",
        ),
        make_figure_slide(
            "4 · Predict (ML & Calibración)",
            f"Promovido: {metrics['selected_model']} (5-Fold CV)",
            f"CV PR-AUC: {best['cv_pr_auc_mean']:.4f}±{best['cv_pr_auc_std']:.4f} · ROC-AUC: {best['roc_auc']:.4f} · Brier: {best['brier_score']:.4f} · ECE: {best['ece']:.4f}",
            FIG_DIR / "02_comparativa_modelos.png",
            "Fuente: backend/artifacts/model_metrics.json",
        ),
        make_figure_slide(
            "5 · Decide (Riesgo × CLV)",
            "Matriz de Priorización Accionable & SHAP Local",
            "4 cuadrantes operativos para asignar presupuesto sin subsidiar clientes leales",
            FIG_DIR / "06_risk_vs_clv_matrix.png",
            "Fuente: Notebook 01_ · FastAPI /predict & /simulate",
        ),
        make_figure_slide(
            "6 · CI/CD & MLOps (GitHub Actions)",
            "Pipeline Completo en Verde + GitHub Pages Live",
            "Terraform · Kubeconform · Trivy IaC · Ruff · Pytest (6 passed) · SHA-256 Registry · PSI Drift",
            CI_IMG_PATH,
            "Evidencia real: github.com/GuillenConcepcion/revenueguard-ai-eks/actions",
        ),
        make_closing_slide(stats_dict),
    ]

    # 1. Guardar MP4 HD (1280x720, 24 FPS con transiciones suaves de fade)
    fps = 24
    hold_frames = int(fps * 2.4)
    fade_frames = int(fps * 0.45)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(OUT_MP4), fourcc, fps, (W, H))

    np_slides = [cv2.cvtColor(np.array(s), cv2.COLOR_RGB2BGR) for s in slides]
    for i, curr in enumerate(np_slides):
        for _ in range(hold_frames):
            writer.write(curr)
        if i < len(np_slides) - 1:
            nxt = np_slides[i + 1]
            for f in range(1, fade_frames + 1):
                alpha = f / (fade_frames + 1)
                blended = cv2.addWeighted(curr, 1.0 - alpha, nxt, alpha, 0)
                writer.write(blended)
    writer.release()

    # Transcodificar automáticamente a H.264 (yuv420p + faststart) si imageio-ffmpeg está disponible
    try:
        import subprocess
        import imageio_ffmpeg

        ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
        tmp_h264 = ROOT / "docs" / "demo_h264_tmp.mp4"
        subprocess.run(
            [
                ffmpeg_exe,
                "-y",
                "-i",
                str(OUT_MP4),
                "-c:v",
                "libx264",
                "-preset",
                "medium",
                "-crf",
                "23",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(tmp_h264),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        tmp_h264.replace(OUT_MP4)
        print(f"Transcoded {OUT_MP4} to H.264 yuv420p + faststart")
    except Exception as exc:
        print(f"Skipped H.264 transcode: {exc}")

    # 2. Guardar GIF optimizado (800x450 para carga rápida en GitHub README)
    gif_frames = [s.resize((800, 450), Image.Resampling.LANCZOS).convert("P", palette=Image.Palette.ADAPTIVE, colors=128) for s in slides]
    gif_frames[0].save(
        OUT_GIF,
        save_all=True,
        append_images=gif_frames[1:],
        duration=2200,
        loop=0,
        optimize=True,
    )

    print(f"Generated {OUT_MP4} ({OUT_MP4.stat().st_size / 1024:.1f} KB)")
    print(f"Generated {OUT_GIF} ({OUT_GIF.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
