const ARCH_STAGES = {
  m1: {
    tone: "purple",
    title: "Module 1: Reliability Gate (Bayesian Surprise Router)",
    body: "Compares live visible and thermal observations against the feedback world prior on a normalized Wan2.2-VAE latent scale. Excess corruption energy maps through a closed-form rational phase law that vanishes identically inside the analytical dead-zone (2δ ≤ v ⇒ φ = 0) so clean sensors never incur spurious restoration.",
    eq: "φ_t^m = e_t^m / (1 + e_t^m),   e_t^m = max(2δ_t^m − v_t^m, 0)",
    proof: "Verified calibration: ρ_max = 1.000 monotonic severity tracking across all 5 sweeps, 0.000 companion bleed, and 0.9813 IR fault AUROC (Figure 5c)."
  },
  m2: {
    tone: "purple",
    title: "Module 2: Adaptive Modality Masking (CN-BDF Schedule)",
    body: "Extends Diffusion Forcing noise levels with continuous sensor reliability φ_t^m and binary availability a_t^m. Clean latents retain low floor noise k_0, degraded observations receive reliability-proportional partial masking, and blinded streams (a_t^m = 0) map seamlessly to pure Gaussian blackout tokens (k_t^m = 1) for missing-modality imagination.",
    eq: "k_t^m = 1 − a_t^m (1 − k_0)(1 − φ_t^m)",
    proof: "Controlled ablation (Table 4b / Table 15): removing availability conditioning (Blind-a) collapses rollout MSE back to the unadapted backbone; Fixed-v inflates clean latent error 13.8×."
  },
  core: {
    tone: "blue",
    title: "Core Hub: 2.54B Causal Scene World Model & W = 6 Memory",
    body: "Initialized from the 20-block 3D block-causal prefix of Wan2.2-TI2V-5B with rank-16 LoRA adaptation (2.52B active merged inference params). Visible and thermal latents attend jointly within each block and strictly causally across six rolling clean-endpoint KV blocks (H_{t-1}, zero future frames), imagining missing modalities during outages and writing denoised states back at k = 0 to close the temporal world loop.",
    eq: "ŝ_t = ⟨ D_θ(u_t, π_t, k_t, H_{t-1}) ⟩_ξ   (W = 6 causal blocks, K = 8)",
    proof: "48 / 48 matched seed-window wins for W = 6 vs. W = 1 (−14.42% H=16 MSE), +1.55 dB blind rollout lead at L = 20 frames, and +5.00 dB end-to-end gain over No-World-Prior (Tables 12 & 18)."
  },
  m3: {
    tone: "crimson",
    title: "Module 3: Modality-Asymmetric Zero-Phase Restoration Cascade",
    body: "Decodes the persistent world state ŝ_t to guide modality-asymmetric restoration. Any uncorrupted stream (ρ_t^m = 0) takes a zero-drift clean bypass directly to fusion, while corrupted streams (ρ_t^m = 1) follow physical causality: Stage A1 strips local additive particles, sensor noise, and infrared stripes before Stage A2 recovers global atmospheric scattering and illumination.",
    eq: "r_t^m = x_t^m + ρ_t^m ( R_ψ^m(x_t, ŝ_t, φ_t) − x_t^m )",
    proof: "SHA-256 bit-exact identity (0.0 max pixel difference) across 60 / 60 bypassed clean pairs; 31.12 dB clean Track A fidelity and 25.36 dB blind Track C OmniDeg leadership (Tables 1 & 2)."
  },
  m4: {
    tone: "purple",
    title: "Module 4: Signed Two-Scale Band-Bounded Fusion Readout",
    body: "Blends restored base luminance and injects signed fine (B_1 = I − G) and structural (B_2 = G − G^3) detail strictly within pointwise restored source envelopes C_{t,j}, preserving gradient polarity while eliminating synthetic halo overshoot. Pairing the frozen world encoder with lightweight task-conditioned routing transfers cleanly to MEF, MFF, and medical brain fusion.",
    eq: "b̃_{t,j} = clip_{[-C_{t,j}, C_{t,j}]} ( b_{t,j}^0 + g_{t,j}(d_{t,j} − b_{t,j}^0) )",
    proof: "Cuts edge artifact ratio N_abf nearly 3× below oracle Text-IF (0.1072 vs. 0.2924), reduces empirical Sobel overshoot by 26.8%–34.7%, and sweeps all 7 MEFB metrics (Tables 1, 13 & 14)."
  }
};

document.addEventListener("DOMContentLoaded", () => {
  // 1. Interactive 5-Stage Symmetric Architecture Explorer
  const archCard = document.getElementById("arch-detail-card");
  const archTitle = document.getElementById("arch-detail-title");
  const archBody = document.getElementById("arch-detail-body");
  const archEq = document.getElementById("arch-detail-eq");
  const archProof = document.getElementById("arch-detail-proof");

  function renderArchStage(key) {
    const item = ARCH_STAGES[key];
    if (!item || !archCard) return;
    archCard.classList.remove("purple", "crimson");
    if (item.tone !== "blue") archCard.classList.add(item.tone);
    archTitle.textContent = item.title;
    archBody.textContent = item.body;
    archEq.textContent = item.eq;
    archProof.textContent = item.proof;
  }

  document.querySelectorAll(".arch-step-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".arch-step-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      renderArchStage(btn.dataset.arch);
    });
  });
  renderArchStage("core");

  // 2. Click-to-Zoom High-Resolution Figure Lightbox
  const lbModal = document.getElementById("fig-lightbox");
  const lbImg = document.getElementById("lightbox-img");
  const lbCap = document.getElementById("lightbox-caption");
  const lbClose = document.getElementById("lightbox-close");

  function closeLightbox() {
    if (lbModal) lbModal.classList.remove("open");
  }

  document.querySelectorAll(".zoomable-fig").forEach((img) => {
    img.addEventListener("click", () => {
      if (!lbModal || !lbImg) return;
      lbImg.src = img.src;
      lbImg.alt = img.alt || "";
      if (lbCap) lbCap.textContent = img.dataset.caption || img.alt || "";
      lbModal.classList.add("open");
    });
  });

  if (lbClose) lbClose.addEventListener("click", closeLightbox);
  if (lbModal) {
    lbModal.addEventListener("click", (e) => {
      if (e.target === lbModal) closeLightbox();
    });
  }
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") closeLightbox();
  });

  // 3. One-click BibTeX Copy (supports both HTTPS/localhost and offline file://)
  const copyBtn = document.getElementById("copy-bibtex-btn");
  if (copyBtn) {
    copyBtn.addEventListener("click", () => {
      const text = document.getElementById("bibtex-content").innerText.trim();
      const markCopied = () => {
        copyBtn.textContent = "Copied!";
        setTimeout(() => {
          copyBtn.textContent = "Copy BibTeX";
        }, 1800);
      };
      if (navigator.clipboard && window.isSecureContext) {
        navigator.clipboard.writeText(text).then(markCopied).catch(() => {
          const ta = document.createElement("textarea");
          ta.value = text;
          ta.style.position = "fixed";
          ta.style.opacity = "0";
          document.body.appendChild(ta);
          ta.select();
          document.execCommand("copy");
          document.body.removeChild(ta);
          markCopied();
        });
      } else {
        const ta = document.createElement("textarea");
        ta.value = text;
        ta.style.position = "fixed";
        ta.style.opacity = "0";
        document.body.appendChild(ta);
        ta.select();
        document.execCommand("copy");
        document.body.removeChild(ta);
        markCopied();
      }
    });
  }

  // 4. Graceful notice for private-share "Code & Weights" pill when standalone
  const codeSoonBtn = document.getElementById("code-soon-btn");
  if (codeSoonBtn) {
    codeSoonBtn.addEventListener("click", (e) => {
      e.preventDefault();
      const orig = codeSoonBtn.dataset.origLabel || codeSoonBtn.innerHTML;
      codeSoonBtn.dataset.origLabel = orig;
      codeSoonBtn.textContent = "Releasing Upon Publication";
      setTimeout(() => {
        codeSoonBtn.innerHTML = orig;
      }, 2200);
    });
  }
});
