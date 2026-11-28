# RetinaGate — Dataset Datasheet (`IDRiD`)

- **Dataset:** Indian Diabetic Retinopathy Image Dataset (`IDRiD`) — `B. Disease Grading`
- **Canonical Source:** IEEE DataPort, DOI: `10.21227/H25W98` (`B. Disease Grading.zip`, `212,405,123` bytes, SHA-256 `8a9f4752b35d74cc35ff48b21ad44f295a6f800110ec218fc2d1c264803e4d8c`)
- **Authors / Citation:** Porwal, P., Pachade, S., Kamble, R., Kokare, M., Deshmukh, G., Sahasrabuddhe, V., & Meriaudeau, F. (2018). *Indian Diabetic Retinopathy Image Dataset (IDRiD)*. IEEE DataPort.
- **Licence:** Creative Commons Attribution 4.0 International (`CC BY 4.0`).
- **Verified Mirror & Canonical Check:** Zenodo record `17219542` (`10.5281/zenodo.17219542`, revision `4`, explicit `cc-by-4.0`) was verified byte-for-byte identical to the canonical IEEE DataPort archive via `scripts/check_ieee_canonical.py` (`results/m1_canonical_check.json`, `archive_sha256_identical: true`, `verification_status: verified_identical`).

---

## 1. Composition & Acquisition

- **Images:** `516` color fundus photographs (`4288 × 2848` pixels, JPEG, `9` EXIF tags per file).
- **Device & Setting:** Kowa VX-10 alpha digital fundus camera (`50°` field of view, macula-centered, dilated pupils), collected at an eye clinic in Nanded, Maharashtra, India.
- **Original Official Split:** `413` Training images / `103` Testing images (`results/m1_idrid_verification.json`).
- **Labels Provided:**
  - `Retinopathy grade` (`0` = No apparent DR, `1` = Mild NPDR, `2` = Moderate NPDR, `3` = Severe NPDR, `4` = Proliferative DR).
  - `Risk of macular edema` (`0` = No DME, `1` = Mild/moderate risk, `2` = Severe DME).
- **Missing Metadata:**
  - **No patient-level identifiers** and **no eye laterality (`OD`/`OS`) labels** are included. Fellow-eye correlation within splits cannot be ruled out.
  - **No ungradable / poor-quality image labels** are included; IDRiD comprises expert-selected adequate-quality images.

---

## 2. Integrity Audit & Observed Duplicates

Byte-level SHA-256 hashing (`results/m1_idrid_audit.json`), near-duplicate correlation (`results/m1_near_duplicate_audit.json`), and original-resolution inspection (`results/m1_exclusion_summary.json`, `configs/idrid_exclusion_manifest.json`) observed the following facts inside the canonical archive without modifying source files:

1. **Cross-split filename reuse:** Both `a. Training Set` and `b. Testing Set` number files starting at `IDRiD_001.jpg`. Canonical identifiers in RetinaGate use SHA-256 of image bytes alongside `<split>/<Image name>`.
2. **Cross-split exact byte-identical pair (`1` pair, conflicting DR grade):**
   - `train/IDRiD_118` (`DR=0, DME=0`) and `test/IDRiD_064` (`DR=3, DME=0`) share identical SHA-256 `505330878f4d4186a71b8001570100b82b6b05cb431e81e2c259d8c584314708` (`406,805` bytes, `0.0` pixel MAE).
3. **Within-train exact byte-identical pairs (`5` pairs):**
   - Conflicting DR grades (`2` pairs): `train/IDRiD_021` (`DR=1`) == `train/IDRiD_391` (`DR=2`); `train/IDRiD_028` (`DR=4`) == `train/IDRiD_327` (`DR=3`).
   - Matching DR grades (`3` pairs): `train/IDRiD_045` (`DR=2, DME=0`) == `train/IDRiD_333` (`DR=2, DME=1`); `train/IDRiD_073` (`DR=2, DME=1`) == `train/IDRiD_375` (`DR=2, DME=1`); `train/IDRiD_079` (`DR=1, DME=0`) == `train/IDRiD_279` (`DR=1, DME=0`).
4. **Within-train original-resolution near-duplicate pair (`1` pair, conflicting DR grade):**
   - `train/IDRiD_013` (`DR=3, DME=0`, EXIF timestamp `2015:12:02 12:16:27`) and `train/IDRiD_397` (`DR=2, DME=0`, EXIF timestamp `2015:12:02 12:16:23`) exhibit identical retinal vascular landmarks on visual inspection (`results/figures/m1_idrid_013_vs_397.png`), central-FOV green-channel NCC `0.96305`, and vessel high-pass NCC `0.71384`, with differing brightness/exposure (`pixel_mae_uint8 = 38.9274`).
5. **Within-test exact duplicates:** `0` pairs.

---

## 3. Original vs. Effective Split Counts (`configs/idrid_exclusion_manifest.json`)

Under the registered deduplication policy (`train/IDRiD_118` excluded; conflicting-DR pairs `021/391`, `028/327`, `013/397` excluded; one canonical copy retained for matching-DR pairs `045`, `073`, `079`; `test/IDRiD_064` excluded from primary test evaluation and retained in the secondary official 103-image sensitivity set):

| Subset | N | G0 | G1 | G2 | G3 | G4 | Non-Referable (`0–1`) | Referable (`2–4`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Original Train** | 413 | 134 | 20 | 136 | 74 | 49 | 154 | 259 |
| **Effective Train** | **403** | **133** | **18** | **132** | **72** | **48** | **151** | **252** |
| **Primary Test (`excl. test/IDRiD_064`)** | **102** | **34** | **5** | **32** | **18** | **13** | **39** | **63** |
| **Secondary Sensitivity (Official Test)** | 103 | 34 | 5 | 32 | 19 | 13 | 39 | 64 |

---

## 4. Known Risks & External Data Status

- **Class imbalance & small N:** Grade 1 has only `18` effective training images, `5` primary test images; test set metrics carry wide bootstrap confidence intervals.
- **No quality labels:** Automated quality diagnostics in RetinaGate are deterministic signal-processing heuristics, not learned gradability models.
- **mBRSET (`5,164` images, `1,291` patients):** Deferred (PhysioNet Credentialed Health Data License v1.5.0+). Not downloaded or used.
