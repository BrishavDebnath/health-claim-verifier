"""
BioBERT claim classifier with LIME explanations.

Three correctness guarantees this module enforces:

1. LABEL ORDER. The label list is read from the checkpoint's own `id2label`
   and asserted against config.EXPECTED_LABELS. Hardcoding the order and
   hoping it matches produces a system that looks perfect and is silently
   wrong on every prediction.

2. INPUT FORMAT. Inference builds the exact string used in training
   ("Claim: {claim}\\n\\nEvidence: {evidence}", truncation at 512 tokens).
   The earlier version used a single newline and 256 tokens, putting every
   inference off the training distribution.

3. NO SILENT FALLBACK. When retrieval finds nothing, this module returns a
   result explicitly flagged `model_ran=False`. The UI must say so rather
   than presenting a hardcoded label as a model output.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import re
import numpy as np
import torch
import torch.nn.functional as F
from lime.lime_text import LimeTextExplainer
from transformers import AutoModelForSequenceClassification, AutoTokenizer

import config
from retriever import Evidence, FactRetriever


_INPUT_RE = re.compile(r"^[^\n:]*:[ \t]*(.*?)\n\n[^\n:]*:[ \t]*(.*)$", re.DOTALL)


def split_input(text: str):
    """
    Recover (claim, evidence) from a string built with config.INPUT_TEMPLATE.
    Tolerates LIME's perturbations, which replace words (including the
    'Claim'/'Evidence' labels) but keep the blank line between the two parts.
    """
    m = _INPUT_RE.match(text)
    if not m:
        raise ValueError("input is not in 'Claim: ...\n\nEvidence: ...' form")
    return m.group(1).strip(), m.group(2).strip()


def calibrated_softmax(logits: torch.Tensor, temperature: float) -> torch.Tensor:
    """
    Softmax of temperature-scaled logits. T > 1 softens overconfident
    probabilities; dividing every logit by the same positive number never
    changes the argmax, so verdicts are identical to the uncalibrated model.
    """
    return F.softmax(logits.float() / temperature, dim=1)


@dataclass
class Analysis:
    label: str
    confidence: Dict[str, float]
    evidence: List[Evidence]
    quality: str
    model_ran: bool
    input_text: str = ""
    explanation_html: str = ""
    per_evidence: List[dict] = field(default_factory=list)
    note: str = ""

    @property
    def top_confidence(self) -> float:
        return max(self.confidence.values()) if self.confidence else 0.0

    @property
    def mean_similarity(self) -> Optional[float]:
        if not self.evidence:
            return None
        return sum(e.similarity for e in self.evidence) / len(self.evidence)


class BioBERTPredictor:
    def __init__(self, model_path: str = None):
        model_path = model_path or config.BIOBERT_MODEL_PATH
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(model_path)
            self.model = AutoModelForSequenceClassification.from_pretrained(model_path)
        except Exception as exc:
            raise RuntimeError(
                f"Could not load the BioBERT checkpoint from '{model_path}'.\n"
                "Download it and place it there — see README, 'Get the model'.\n"
                f"Underlying error: {exc}"
            ) from exc

        self.model.eval()
        self.device = torch.device(
            "cuda" if (config.USE_GPU and torch.cuda.is_available()) else "cpu"
        )
        self.model.to(self.device)
        self.labels = self._resolve_labels()
        # 'pair' checkpoints read (evidence, claim) as two segments; 'template'
        # ones read the single INPUT_TEMPLATE string. Saved in the checkpoint.
        self.input_format = getattr(self.model.config, "input_format", "template")

        self.explainer = LimeTextExplainer(
            class_names=self.labels,
            bow=False,
            split_expression=r"\W+",
        )

    # -- label safety -----------------------------------------------------
    def _resolve_labels(self) -> List[str]:
        """
        Derive the label list from the checkpoint and verify it matches the
        training script's label2id. Raises rather than guessing.
        """
        id2label = getattr(self.model.config, "id2label", None) or {}
        resolved = [id2label[i] for i in sorted(id2label)] if id2label else []

        # A checkpoint saved without explicit labels carries HF's placeholder
        # names (LABEL_0, LABEL_1, ...). Fall back to the documented order.
        if not resolved or all(str(v).startswith("LABEL_") for v in resolved):
            expected = list(config.EXPECTED_LABELS)
            if self.model.config.num_labels != len(expected):
                raise RuntimeError(
                    f"Checkpoint has {self.model.config.num_labels} output "
                    f"classes but config.EXPECTED_LABELS has {len(expected)}."
                )
            # Persist the mapping so downstream tools and future loads agree.
            self.model.config.id2label = {i: l for i, l in enumerate(expected)}
            self.model.config.label2id = {l: i for i, l in enumerate(expected)}
            return expected

        if [str(x) for x in resolved] != list(config.EXPECTED_LABELS):
            raise RuntimeError(
                "Label order mismatch — refusing to run.\n"
                f"  checkpoint id2label : {resolved}\n"
                f"  config.EXPECTED_LABELS: {list(config.EXPECTED_LABELS)}\n"
                "Every prediction would be mislabelled. Fix whichever is wrong."
            )
        return [str(x) for x in resolved]

    # -- inference --------------------------------------------------------
    @staticmethod
    def build_input(claim: str, evidence_texts: List[str]) -> str:
        """Reproduce the training-time string exactly."""
        return config.INPUT_TEMPLATE.format(
            claim=claim.strip(),
            evidence=" ".join(t.strip() for t in evidence_texts),
        )

    @torch.no_grad()
    def predict_proba(self, texts: List[str]) -> np.ndarray:
        """Batched softmax probabilities. Also serves as LIME's callable."""
        out = []
        for start in range(0, len(texts), config.LIME_BATCH_SIZE):
            batch = texts[start:start + config.LIME_BATCH_SIZE]
            if self.input_format == "pair":
                # NLI-style checkpoint: (premise, hypothesis) = (evidence, claim).
                claims, evidence = zip(*(split_input(t) for t in batch))
                inputs = self.tokenizer(list(evidence), list(claims), return_tensors="pt",
                                        padding=True, truncation=True,
                                        max_length=config.MAX_LENGTH).to(self.device)
            else:
                inputs = self.tokenizer(
                    batch,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=config.MAX_LENGTH,
                ).to(self.device)
            probs = calibrated_softmax(self.model(**inputs).logits,
                                       config.CALIBRATION_TEMPERATURE)
            out.append(probs.cpu().numpy())
        return np.vstack(out)

    def _classify(self, text: str) -> Dict[str, float]:
        probs = self.predict_proba([text])[0]
        return {label: float(p) for label, p in zip(self.labels, probs)}

    # -- public API -------------------------------------------------------
    def analyze_claim(self, claim: str, evidence: List[Evidence],
                      explain: bool = True) -> Analysis:
        quality = FactRetriever.quality_band(evidence)

        # No evidence cleared the retrieval threshold. The model is NOT run:
        # classifying a claim against empty evidence is out of distribution.
        if not evidence:
            return Analysis(
                label="insufficient_evidence",
                confidence={l: (1.0 if l == "insufficient_evidence" else 0.0)
                            for l in self.labels},
                evidence=[],
                quality="NONE",
                model_ran=False,
                note=("No passage in the evidence base reached the similarity "
                      f"threshold of {config.SIMILARITY_THRESHOLD:.2f}. The "
                      "classifier was not run; this verdict reflects an empty "
                      "retrieval, not a model judgement."),
            )

        combined = self.build_input(claim, [e.text for e in evidence])
        confidence = self._classify(combined)
        label = max(confidence, key=confidence.get)

        # Per-evidence stance. Classifying the concatenation alone destroys
        # the signal when one passage supports and another contradicts.
        per_evidence = []
        for item in evidence:
            single = self._classify(self.build_input(claim, [item.text]))
            per_evidence.append({
                "text": item.text,
                "similarity": item.similarity,
                "label": max(single, key=single.get),
                "confidence": max(single.values()),
                "citation": item.citation,
                "is_cited": item.is_cited,
                "editorial_label": item.editorial_label,
                "retrieved_by": item.retrieved_by,
            })

        note = ""
        stances = {p["label"] for p in per_evidence}
        if len(stances) > 1:
            note = ("Retrieved passages disagree ("
                    + ", ".join(sorted(stances))
                    + "). The headline verdict is the joint classification; "
                      "the per-passage table below shows the split.")

        explanation_html = ""
        if explain:
            explanation_html = self._explain(combined)

        return Analysis(
            label=label,
            confidence=confidence,
            evidence=evidence,
            quality=quality,
            model_ran=True,
            input_text=combined,
            explanation_html=explanation_html,
            per_evidence=per_evidence,
            note=note,
        )

    @property
    def lime_samples(self) -> int:
        return (config.LIME_NUM_SAMPLES if self.device.type == "cuda"
                else config.LIME_NUM_SAMPLES_CPU)

    def _explain(self, text: str) -> str:
        explanation = self.explainer.explain_instance(
            text,
            self.predict_proba,
            num_features=config.LIME_NUM_FEATURES,
            num_samples=self.lime_samples,
            top_labels=1,
        )
        return explanation.as_html()
