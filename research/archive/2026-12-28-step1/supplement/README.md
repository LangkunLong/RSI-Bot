# Step 1 entry attribution v2 | archival supplement

Six retained scripts are stored as inert text. No experiment was rerun to build this supplement. From the extracted root use sha256sum -c SHA256SUMS. ORIGINAL.sha256 identifies the original scripts before redaction and suffix changes.

## Source identity
Public base 3ea83be696d6ca75c46e44421a94ae5d848d1ca1
Private candidate entry-v2.zip (separate), 149387 bytes
a5bc57b5f96c0abfec6f24fa92f63abc2754f233770942240f96c44778b16501
Only these two code files changed from the pilot
425b77a084a40eb5b6e82aeab0ec62675520699924921504026048a0f4b64574  core/price_volume_agents.py
b8fcba4d94b9ab056df6129d5f787a17eee34fe94a6bcc2bfac63c19f3742400  core/selection/continuous.py
Unchanged observer
06d8cb665aae1d5c31055aeebef83145c2266bde29abff4bda3c825716a45e57  core/selection/entry_attribution.py

## Redaction and use
- ada_test.py replaces the absolute trusted repository location with <PUBLIC_CHECKOUT>. To check the synthetic boundaries offline in a disposable directory, place the verified v2 source under candidate beside a working copy named ada_test.py, substitute the trusted checkout path, and run python -IB ada_test.py with dependencies already available. Keep assertions enabled.
- exec_old.py replaces the private pilot root and sibling folder with <PILOT_ROOT> and <PILOT_DIR>. It used four saved settlements to reach the blocked fifth request. exec_check.py replaces the private cap digest with <PRIVATE_CAP_SHA256>. These require the original restricted offline inputs and separate trusted gates. No serialized state is included. Never load an untrusted pickle.
- seal.sh replaces the sibling folder with <PILOT_DIR>. It records packaging and plan generation. ZIP metadata can affect rebuilt archive hashes.
- checkpoint.py and postmortem/extract.py preserve original bytes. They are private-input processing scripts. Their outputs can include confidential journals, prompts and responses and must remain private.
- No gate, private seals, manifests from the run, journals, market inputs, private fixture, model content or deployment material is included. The original launcher hash is 751fe16c766f75cdb28ed4b2edfbc1ddf5f091e39a364fa67f14cf634555886c. No standalone scripts for the later independent parity audit, interpretation review or arithmetic challenge were retained in the experiment folder. Nothing was reconstructed. This supplement alone cannot reproduce private trajectories.

## Recorded checks and negative finding
The original offline boundary and independent checks passed. The pilot baseline was 15558 bytes plus 836 bytes of labels, exceeding the shared 16384 limit by 10. The repair preserved baseline evidence and separately bounded labels at 4096. Synthetic 16384 + 4096 passed. One extra byte in either allocation failed. Normal and correction parity passed. The independent review found 33 matching baseline requests after dependent hash normalization, 18 labeled requests, 17 correction reserves and one actual correction.

All four fresh paths completed. B minus A total return in percentage points was -16.52545 base and -13.64993 stress for pair one, -17.48404 and -15.04706 for pair two. Drawdown was lower in B. The improvement criterion failed. Two repetitions on exposed historical data with stochastic draws cannot establish whether attribution improved learning. No outer-loop revision occurred.
