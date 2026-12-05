# Technical report

`report.md` is the dated, versioned source of the interim engineering report. It separates
measured results from open experiments. `../progress.md` records subsequent validation.

Generate the PDF from the repository root:

```bash
uv run --with reportlab --with markdown-it-py python docs/report/build_pdf.py
pdftoppm -scale-to 1200 -png output/pdf/uav-technical-report.pdf tmp/pdfs/report
```

The generated PDF is `output/pdf/uav-technical-report.pdf` (gitignored). Inspect the rendered
pages after changing the source. The renderer supports the headings, paragraphs, simple
lists, tables and explicit page breaks used in this report.

Update both the report's date and the footer in `build_pdf.py` when publishing a new dated
edition. Do not replace unmeasured flight, ML or device results with estimates.

The 27 October edition incorporates the supplied AI HAT+ 2 / Hailo-10H target: see
[ADR-0011](../decisions/0011-ai-hat-2-target.md), the [setup evidence](../../edge/hailo/SETUP.md)
and [current progress](../progress.md). It includes two complete development qualifiers, custom
NPU timing/telemetry and the verified Kaggle GPU training pipeline, while retaining
incomplete attempts and the remaining study/HIL limits.
