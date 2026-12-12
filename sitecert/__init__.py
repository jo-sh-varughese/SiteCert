"""SiteCert: site calibration, drift auditing and sample-complexity certification for
cross-hospital computational pathology. Primary task: cervical biopsy grading
(normal / LSIL / HSIL / cancer); cross-cancer extension: cervical, oral and endometrial.

The package operates on per-case feature embeddings, labels and model logits grouped by
acquisition site, so it is agnostic to the upstream feature extractor (a CNN, a pathology
foundation model or hand-crafted stain features).

Sub-packages
------------
data         cohort schema, public-dataset registry, semi-synthetic multi-site benchmark
drift        covariate and label shift diagnostics (MMD, classifier two-sample test, BBSE, MLLS)
calibration  calibration metrics and post-hoc recalibration maps
conformal    split, label-shift-weighted and covariate-shift-weighted conformal prediction,
             conformal risk control
certify      finite-sample bounds, sample-complexity estimation N*(eps, delta), certificates
viz          publication figures
"""
from sitecert.data.schema import Cohort, SiteData

__all__ = ["Cohort", "SiteData", "__version__"]
__version__ = "0.1.0"
