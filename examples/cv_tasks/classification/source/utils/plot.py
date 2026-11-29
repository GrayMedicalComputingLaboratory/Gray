"""Classification evaluation plots and interactive error-case gallery."""
from __future__ import annotations

import csv
import json
import logging
from pathlib import Path
from typing import Any, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.calibration import calibration_curve
from sklearn.metrics import auc, confusion_matrix, precision_recall_curve, roc_curve
from sklearn.preprocessing import label_binarize

_LOGGER = logging.getLogger(__name__)


def _arrays(y_true: Any, probabilities: Any) -> tuple[np.ndarray, np.ndarray]:
    """Validate aligned labels and N-by-C class probabilities."""
    labels = np.asarray(y_true).reshape(-1)
    scores = np.asarray(probabilities, dtype=float)
    if scores.ndim == 1:
        scores = np.column_stack((1 - scores, scores))
    if labels.size == 0 or scores.ndim != 2 or scores.shape[0] != len(labels):
        raise ValueError("expected non-empty labels and aligned N-by-C probabilities")
    if scores.shape[1] < 2 or not np.isfinite(scores).all() or np.any((scores < 0) | (scores > 1)):
        raise ValueError("probabilities must be finite, in [0, 1], with at least two classes")
    return labels, scores


def plot_classification_report(
    y_true: Any,
    probabilities: Any,
    output_dir: str | Path,
    *,
    class_names: Sequence[str] | None = None,
    fold_metrics: Sequence[dict[str, Any]] | None = None,
) -> list[Path]:
    """Save confusion, ROC, PR, calibration, confidence, per-class, and fold plots."""
    labels, scores = _arrays(y_true, probabilities)
    classes = np.arange(scores.shape[1])
    names = list(class_names or map(str, classes))
    if len(names) != len(classes):
        raise ValueError("class_names length must match the probability class dimension")
    predicted, confidence = scores.argmax(1), scores.max(1)
    truth = label_binarize(labels, classes=classes)
    if len(classes) == 2 and truth.shape[1] == 1:
        truth = np.column_stack((1 - truth[:, 0], truth[:, 0]))
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    plt.style.use("dark_background")
    saved: list[Path] = []

    def save(name: str) -> None:
        path = output / f"{name}.png"
        plt.tight_layout()
        plt.savefig(path, dpi=150, facecolor="#090b0e", bbox_inches="tight")
        plt.close()
        saved.append(path)

    matrix = confusion_matrix(labels, predicted, labels=classes)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    normalized = matrix / np.maximum(matrix.sum(1, keepdims=True), 1)
    for axis, data, title, fmt in (
        (axes[0], matrix, "Confusion Matrix / Count", "d"),
        (axes[1], normalized, "Confusion Matrix / Normalized", ".2f"),
    ):
        image = axis.imshow(data, cmap="magma")
        axis.set(title=title, xlabel="Predicted", ylabel="Ground truth")
        axis.set_xticks(classes, names, rotation=30)
        axis.set_yticks(classes, names)
        for (row, col), value in np.ndenumerate(data):
            axis.text(col, row, format(value, fmt), ha="center", va="center", color="white")
        fig.colorbar(image, ax=axis, fraction=.046)
    save("confusion_matrix")

    plt.figure(figsize=(7, 6)); aucs = []
    for i, name in enumerate(names):
        if np.unique(truth[:, i]).size < 2:
            continue
        fpr, tpr, _ = roc_curve(truth[:, i], scores[:, i]); area = auc(fpr, tpr); aucs.append(area)
        plt.plot(fpr, tpr, label=f"{name} AUC {area:.3f}")
    plt.plot([0, 1], [0, 1], "--", color="#77818b")
    plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate")
    plt.title(f"ROC / Macro AUC {np.mean(aucs):.3f}" if aucs else "ROC")
    plt.legend(); save("roc_curve")

    plt.figure(figsize=(7, 6)); pr_aucs = []
    for i, name in enumerate(names):
        precision, recall, _ = precision_recall_curve(truth[:, i], scores[:, i])
        area = auc(recall, precision); pr_aucs.append(area)
        plt.plot(recall, precision, label=f"{name} AUC {area:.3f}")
    plt.xlabel("Recall"); plt.ylabel("Precision")
    plt.title(f"Precision-Recall / Macro AUC {np.mean(pr_aucs):.3f}"); plt.legend()
    save("precision_recall_curve")

    plt.figure(figsize=(7, 6))
    for i, name in enumerate(names):
        if np.unique(truth[:, i]).size < 2:
            continue
        fraction, mean = calibration_curve(truth[:, i], scores[:, i], n_bins=10)
        plt.plot(mean, fraction, marker="o", label=name)
    plt.plot([0, 1], [0, 1], "--", color="#77818b", label="Ideal")
    plt.xlabel("Mean predicted probability"); plt.ylabel("Observed fraction")
    plt.title("Calibration Curve"); plt.legend(); save("calibration_curve")

    correct = predicted == labels
    plt.figure(figsize=(7, 5))
    plt.hist(confidence[correct], bins=20, alpha=.75, label="Correct", color="#35c897")
    plt.hist(confidence[~correct], bins=20, alpha=.75, label="Incorrect", color="#ff647c")
    plt.xlabel("Confidence"); plt.ylabel("Samples"); plt.title("Prediction Confidence")
    plt.legend(); save("confidence_distribution")

    per_class = []
    for i, name in enumerate(names):
        tp = int(((predicted == i) & (labels == i)).sum())
        fp = int(((predicted == i) & (labels != i)).sum())
        fn = int(((predicted != i) & (labels == i)).sum())
        p, r = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
        per_class.append((name, p, r, 2 * p * r / max(p + r, 1e-12)))
    x, width = np.arange(len(names)), .24
    plt.figure(figsize=(max(8, len(names) * 1.3), 5))
    for j, (key, color) in enumerate(((1, "#4ca6ff"), (2, "#35c897"), (3, "#f2bb55"))):
        plt.bar(x + (j - 1) * width, [row[key] for row in per_class], width,
                label=("Precision", "Recall", "F1")[j], color=color)
    plt.xticks(x, names, rotation=30); plt.ylim(0, 1); plt.title("Per-Class Metrics")
    plt.legend(); save("per_class_metrics")

    if fold_metrics:
        metrics = sorted(set().union(*(row.keys() for row in fold_metrics)) - {"fold"})
        plt.figure(figsize=(8, 5))
        for metric in metrics:
            plt.plot([r.get("fold", i) for i, r in enumerate(fold_metrics)],
                     [r.get(metric, np.nan) for r in fold_metrics], marker="o", label=metric)
        plt.xlabel("Fold"); plt.title("Fold Performance Comparison"); plt.legend()
        save("fold_performance")
    return saved


class ErrorCaseGallery:
    """Generate an interactive, filterable HTML view of OOF predictions."""

    def __init__(self, *, high_confidence: float = .9, low_confidence: float = .5):
        """Configure thresholds used to label high- and low-confidence cases."""
        if not 0 <= low_confidence <= high_confidence <= 1:
            raise ValueError("thresholds must satisfy 0 <= low <= high <= 1")
        self.high_confidence, self.low_confidence = high_confidence, low_confidence

    def classify_errors(self, oof_df: Any) -> list[dict[str, Any]]:
        """Normalize OOF rows and label FP, FN, misclassified, and confidence cases."""
        rows = oof_df.to_dict(orient="records") if hasattr(oof_df, "to_dict") else list(oof_df)
        result = []
        for source in rows:
            row = dict(source)
            truth = row.get("y_true", row.get("target", row.get("gt_class")))
            probabilities = row.get("probabilities", row.get("probs", []))
            if isinstance(probabilities, str):
                probabilities = json.loads(probabilities)
            probabilities = np.asarray(probabilities, dtype=float).reshape(-1)
            pred = row.get("y_pred", row.get("predicted_class"))
            if probabilities.size:
                pred = int(probabilities.argmax()) if pred is None else pred
                confidence = float(probabilities.max())
            else:
                confidence = float(row.get("confidence", 0))
                probabilities = np.array([])
            truth, pred = str(truth), str(pred)
            wrong = truth != pred
            if not wrong:
                kind = "correct"
            elif (truth, pred) == ("0", "1"):
                kind = "FP"
            elif (truth, pred) == ("1", "0"):
                kind = "FN"
            else:
                kind = "misclassified"
            if wrong and confidence >= self.high_confidence:
                kind = "high-confidence"
            elif not wrong and confidence <= self.low_confidence:
                kind = "low-confidence"
            row.update(sample_id=str(row.get("sample_id", row.get("id", ""))),
                       fold=row.get("fold", 0), y_true=truth, y_pred=pred,
                       confidence=confidence, probabilities=probabilities.tolist(),
                       error_type=kind)
            result.append(row)
        return result

    def generate(self, oof_df: Any, output_dir: str | Path) -> dict[str, Path]:
        """Classify records and write the interactive gallery plus CSV."""
        return self.create_html(self.classify_errors(oof_df), output_dir)

    def create_html(self, cases: Sequence[dict[str, Any]], output_dir: str | Path) -> dict[str, Path]:
        """Write gallery HTML and its unfiltered CSV companion."""
        output = Path(output_dir); output.mkdir(parents=True, exist_ok=True)
        html_path, csv_path = output / "error_gallery.html", output / "error_cases.csv"
        payload = json.dumps(list(cases), ensure_ascii=False).replace("</", "<\\/")
        html_path.write_text(_GALLERY.replace("__CASES__", payload), encoding="utf-8")
        fields = list(cases[0]) if cases else ["sample_id", "fold", "y_true", "y_pred", "confidence", "error_type"]
        with csv_path.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore"); writer.writeheader()
            writer.writerows(cases)
        _LOGGER.info("OOF error gallery written to %s", html_path)
        return {"html": html_path, "csv": csv_path}


_GALLERY = r'''<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>OOF Error Gallery</title><style>
:root{color-scheme:dark;--bg:#080a0d;--panel:#101419;--line:#252d36;--muted:#8c99a7;--text:#e8edf2;--green:#42d3a2;--red:#ff6c7c;--blue:#66aaff}*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--text);font:14px/1.45 Inter,Segoe UI,Arial,sans-serif}header{height:64px;border-bottom:1px solid var(--line);padding:0 30px;display:flex;align-items:center;justify-content:space-between;background:#0b0e12;position:sticky;top:0}.brand{font-weight:650}.brand b{color:var(--green);margin-right:9px}.muted,.label{color:var(--muted)}.wrap{max-width:1440px;margin:auto;padding:28px 30px}.eyebrow,.label{font-size:11px}.eyebrow{text-transform:uppercase;letter-spacing:1px}.title{font-size:23px;font-weight:650;margin:5px 0 22px}.stats{display:grid;grid-template-columns:repeat(4,1fr);border:1px solid var(--line);background:var(--panel);margin-bottom:22px}.stat{padding:16px 20px;border-right:1px solid var(--line)}.stat:last-child{border:0}.stat strong{display:block;font-size:23px;margin-top:4px}.filters{display:flex;gap:10px;align-items:end;flex-wrap:wrap;border-bottom:1px solid var(--line);padding-bottom:16px;margin-bottom:14px}.field{display:grid;gap:6px}input,select,button{height:36px;background:#0b0e12;color:var(--text);border:1px solid #303944;border-radius:4px;padding:0 10px;font:inherit}input{width:180px}button{cursor:pointer}.export{margin-left:auto;background:#17352e;border-color:#245746;color:#8ae3c3}.count{color:var(--muted);font-size:12px}.grid{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:12px}.case{border:1px solid var(--line);background:var(--panel);border-radius:5px;overflow:hidden;cursor:pointer}.case:hover{border-color:#526171}.thumb{height:145px;background:#171d24;display:grid;place-items:center;color:#647282;background-size:cover;background-position:center;position:relative}.fold{position:absolute;top:9px;left:9px;background:#080a0dcc;padding:3px 7px;border-radius:3px;font-size:10px;color:#fff}.body{padding:12px}.row{display:flex;justify-content:space-between;gap:8px}.id{font-weight:600;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}.tag{font-size:10px;padding:3px 6px;border-radius:3px;background:#3b2228;color:#ff9ba6}.classes{display:grid;grid-template-columns:1fr 1fr;gap:8px;margin-top:12px;color:var(--muted);font-size:10px}.classes b{display:block;color:var(--text);font-size:13px}.bar{height:3px;background:#252d35;margin-top:12px}.bar i{display:block;height:100%;background:var(--green)}.empty{grid-column:1/-1;padding:48px;text-align:center;color:var(--muted)}.modal{position:fixed;inset:0;background:#000b;display:none;place-items:center;padding:20px}.dialog{width:min(720px,100%);background:var(--panel);border:1px solid #303944;border-radius:6px;padding:20px}.detail{display:grid;grid-template-columns:1fr 1fr;gap:20px;margin-top:20px}.preview{min-height:250px;background:#171d24;display:grid;place-items:center;color:var(--muted);background-size:cover}.prob{padding:9px 0;border-bottom:1px solid var(--line);color:var(--muted)}.prob b{float:right;color:var(--text)}@media(max-width:1000px){.grid{grid-template-columns:repeat(3,1fr)}}@media(max-width:700px){.wrap{padding:20px 15px}header{padding:0 15px}.stats{grid-template-columns:repeat(2,1fr)}.grid{grid-template-columns:repeat(2,minmax(0,1fr))}.detail{grid-template-columns:1fr}.export{margin-left:0}}@media(max-width:430px){.grid{grid-template-columns:1fr}input{width:100%}.field{width:100%}.count{width:100%}}
</style></head><body><header><div class="brand">Error Analysis</div><span class="muted">EXPERIMENT / RUN_2026_001</span></header><main class="wrap"><div class="eyebrow">OOF Evaluation</div><div class="title">Error Gallery</div><section class="stats"><div class="stat"><span class="label">Samples</span><strong id="total">0</strong></div><div class="stat"><span class="label">Misclassified</span><strong id="errors">0</strong></div><div class="stat"><span class="label">High-confidence errors</span><strong id="high">0</strong></div><div class="stat"><span class="label">Folds</span><strong id="folds">0</strong></div></section><section class="filters"><div class="field"><span class="label">Search</span><input id="q" placeholder="Sample ID"></div><div class="field"><span class="label">Error Type</span><select id="type"><option value="all">All</option><option>FP</option><option>FN</option><option>high-confidence</option><option>low-confidence</option><option>misclassified</option><option>correct</option></select></div><div class="field"><span class="label">Fold</span><select id="fold"><option value="all">All folds</option></select></div><div class="field"><span class="label">GT Class</span><select id="gt"><option value="all">All classes</option></select></div><div class="field"><span class="label">Predicted Class</span><select id="pred"><option value="all">All classes</option></select></div><div class="field"><span class="label">Sort</span><select id="sort"><option value="conf">Confidence</option><option value="low">Confidence low first</option><option value="gt">GT probability</option></select></div><button class="export" id="export">↓ Export CSV</button><span class="count" id="count"></span></section><section id="grid" class="grid"></section></main><div class="modal" id="modal"><div class="dialog"><div class="row"><b id="detailTitle">Prediction detail</b><button id="close">✕</button></div><div class="detail"><div id="preview" class="preview">Image preview unavailable</div><div><div class="classes"><div>Ground Truth<b id="detailGT"></b></div><div>Prediction<b id="detailPred"></b></div></div><p id="confidence" class="muted"></p><h4>Class probabilities</h4><div id="probs"></div></div></div></div></div><script>
const data=__CASES__, $=s=>document.querySelector(s), esc=s=>String(s??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c])),fold=x=>String(x.fold??0),wrong=x=>String(x.y_true)!==String(x.y_pred);$('#total').textContent=data.length;$('#errors').textContent=data.filter(wrong).length;$('#high').textContent=data.filter(x=>wrong(x)&&x.confidence>=.9).length;$('#folds').textContent=new Set(data.map(fold)).size;for(const f of [...new Set(data.map(fold))].sort())$('#fold').insertAdjacentHTML('beforeend',`<option>${esc(f)}</option>`);const classes=[...new Set(data.flatMap(x=>[String(x.y_true),String(x.y_pred)]))].sort();for(const c of classes){$('#gt').insertAdjacentHTML('beforeend',`<option>${esc(c)}</option>`);$('#pred').insertAdjacentHTML('beforeend',`<option>${esc(c)}</option>`)}function selected(){let a=data.filter(x=>(!$('#q').value||x.sample_id.toLowerCase().includes($('#q').value.toLowerCase()))&&($('#type').value==='all'||x.error_type===$('#type').value)&&($('#fold').value==='all'||fold(x)===$('#fold').value)&&($('#gt').value==='all'||String(x.y_true)===$('#gt').value)&&($('#pred').value==='all'||String(x.y_pred)===$('#pred').value));let mode=$('#sort').value;a.sort((x,y)=>mode==='low'?x.confidence-y.confidence:mode==='gt'?(y.probabilities?.[+y.y_true]||0)-(x.probabilities?.[+x.y_true]||0):y.confidence-x.confidence);return a}function render(){let rows=selected();$('#count').textContent=`${rows.length} cases`;$('#grid').innerHTML=rows.length?rows.map((x,i)=>`<article class="case" data-i="${data.indexOf(x)}"><div class="thumb" style="${x.image_path?`background-image:url('${esc(x.image_path)}')`:''}"><span class="fold">FOLD ${esc(fold(x))}</span>${x.image_path?'':'Sample preview'}</div><div class="body"><div class="row"><span class="id">${esc(x.sample_id||`Sample ${i+1}`)}</span><span class="tag">${esc(x.error_type)}</span></div><div class="classes"><div>GROUND TRUTH<b>${esc(x.y_true)}</b></div><div>PREDICTION<b>${esc(x.y_pred)}</b></div></div><div class="row" style="margin-top:10px"><span class="muted">Confidence</span><b>${(x.confidence*100).toFixed(1)}%</b></div><div class="bar"><i style="width:${x.confidence*100}%"></i></div></div></article>`).join(''):'<div class="empty">No samples match these filters.</div>';document.querySelectorAll('.case').forEach(el=>el.onclick=()=>show(data[+el.dataset.i]))}function show(x){$('#detailTitle').textContent=x.sample_id;$('#detailGT').textContent=x.y_true;$('#detailPred').textContent=x.y_pred;$('#confidence').textContent=`${x.error_type} · ${(x.confidence*100).toFixed(2)}% · Fold ${fold(x)}`;$('#preview').style.backgroundImage=x.image_path?`url('${x.image_path}')`:'';$('#preview').textContent=x.image_path?'':'Image preview unavailable';$('#probs').innerHTML=(x.probabilities||[]).map((p,i)=>`<div class="prob">Class ${i}<b>${(p*100).toFixed(2)}%</b></div>`).join('')||'Probabilities unavailable';$('#modal').style.display='grid'}document.querySelectorAll('#q,#type,#fold,#gt,#pred,#sort').forEach(x=>x.addEventListener('input',render));$('#close').onclick=()=>$('#modal').style.display='none';$('#modal').onclick=e=>{if(e.target.id==='modal')e.currentTarget.style.display='none'};$('#export').onclick=()=>{let rows=selected(),keys=['sample_id','fold','y_true','y_pred','confidence','error_type'];let csv=[keys.join(','),...rows.map(x=>keys.map(k=>`"${String(x[k]??'').replaceAll('"','""')}"`).join(','))].join('\n'),a=document.createElement('a');a.href=URL.createObjectURL(new Blob([csv],{type:'text/csv'}));a.download='filtered_error_cases.csv';a.click();URL.revokeObjectURL(a.href)};render();</script></body></html>'''
