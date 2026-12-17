// Capture private owner stats trigger BEFORE deferred VerCount runs, and clean URL so VerCount logs the canonical page path
let __omnispecRevealStats = false;
(function () {
  try {
    const params = new URLSearchParams(window.location.search);
    const hasHash = window.location.hash.toLowerCase() === "#stats";
    const hasQuery = params.get("stats") === "1";
    if (hasHash || hasQuery) {
      __omnispecRevealStats = true;
      params.delete("stats");
      const cleanQuery = params.toString();
      const cleanUrl = window.location.pathname + (cleanQuery ? `?${cleanQuery}` : "");
      window.history.replaceState(null, "", cleanUrl);
    }
  } catch (_) {}
})();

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
  const prefersReduced = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  const isFinePointer = window.matchMedia && window.matchMedia("(hover: hover) and (pointer: fine)").matches;

  // ========================================================================
  // 1. INTERACTIVE 5-STAGE SYMMETRIC ARCHITECTURE EXPLORER (Hover & Click)
  // ========================================================================
  const archCard = document.getElementById("arch-detail-card");
  const archTitle = document.getElementById("arch-detail-title");
  const archBody = document.getElementById("arch-detail-body");
  const archEq = document.getElementById("arch-detail-eq");
  const archProof = document.getElementById("arch-detail-proof");
  let currentArchKey = "core";

  function renderArchStage(key, animate = true) {
    const item = ARCH_STAGES[key];
    if (!item || !archCard) return;
    currentArchKey = key;
    document.querySelectorAll(".arch-step-btn").forEach((b) => {
      b.classList.toggle("active", b.dataset.arch === key);
    });
    archCard.classList.remove("purple", "crimson");
    if (item.tone !== "blue") archCard.classList.add(item.tone);
    archTitle.textContent = item.title;
    archBody.textContent = item.body;
    archEq.textContent = item.eq;
    archProof.textContent = item.proof;
    if (animate && !prefersReduced) {
      archCard.classList.remove("swapping");
      void archCard.offsetWidth;
      archCard.classList.add("swapping");
    }
  }

  document.querySelectorAll(".arch-step-btn").forEach((btn) => {
    btn.addEventListener("click", () => renderArchStage(btn.dataset.arch, true));
    btn.addEventListener("mouseenter", () => {
      if (btn.dataset.arch && btn.dataset.arch !== currentArchKey) {
        renderArchStage(btn.dataset.arch, true);
      }
    });
  });
  renderArchStage("core", false);

  // ========================================================================
  // 2. LIVE CN-BDF RELIABILITY PHASE & OUTAGE PLAYGROUND
  // ========================================================================
  const slider = document.getElementById("cnbdf-slider");
  const outageChk = document.getElementById("cnbdf-outage-chk");
  const deltaVal = document.getElementById("cnbdf-delta-val");
  const phiVal = document.getElementById("cnbdf-phi-val");
  const kVal = document.getElementById("cnbdf-k-val");
  const routeVal = document.getElementById("cnbdf-route-val");
  const modeBadge = document.getElementById("cnbdf-mode-badge");
  const meterFill = document.getElementById("cnbdf-meter-fill");
  const liveDot = document.getElementById("cnbdf-dot");
  const presetChips = Array.from(document.querySelectorAll(".preset-chip"));

  const V_PRIOR = 0.80;
  const K0_FLOOR = 0.05;

  function updateCNBDF(syncArch = false) {
    if (!slider) return;
    const delta = parseFloat(slider.value);
    const isOutage = outageChk && outageChk.checked;
    const avail = isOutage ? 0 : 1;
    const excess = Math.max(2 * delta - V_PRIOR, 0);
    const phi = excess / (1 + excess);
    const k = 1 - avail * (1 - K0_FLOOR) * (1 - phi);

    if (deltaVal) deltaVal.textContent = delta.toFixed(2);
    if (phiVal) phiVal.textContent = isOutage ? "1.000*" : phi.toFixed(3);
    if (kVal) kVal.textContent = k.toFixed(3);

    modeBadge.classList.remove("active-restore", "outage-mode");
    if (isOutage) {
      modeBadge.textContent = "Blind Outage Imagination (a = 0, W = 6 Rollout)";
      modeBadge.classList.add("outage-mode");
      if (routeVal) routeVal.textContent = "W=6 Imagine";
      if (meterFill) {
        meterFill.style.width = "100%";
        meterFill.style.background = "linear-gradient(90deg, #6b589b, #9333ea)";
      }
      if (liveDot) {
        liveDot.style.background = "#6b589b";
        liveDot.style.boxShadow = "0 0 0 5px rgba(107, 88, 155, 0.24)";
      }
      if (syncArch) renderArchStage("core", true);
    } else if (phi <= 1e-6) {
      modeBadge.textContent = "Zero-Phase Clean Bypass (ρ = 0, SHA-256 Exact)";
      if (routeVal) routeVal.textContent = "Bit-Exact";
      if (meterFill) {
        meterFill.style.width = `${Math.max(4, (delta / 3.0) * 100)}%`;
        meterFill.style.background = "linear-gradient(90deg, #2e6196, #38bdf8)";
      }
      if (liveDot) {
        liveDot.style.background = "#2e6196";
        liveDot.style.boxShadow = "0 0 0 5px rgba(46, 97, 150, 0.20)";
      }
      if (syncArch) renderArchStage("m1", true);
    } else {
      modeBadge.textContent = `Active Zero-Phase Cascade (ρ = 1, A1 Local → A2 Global)`;
      modeBadge.classList.add("active-restore");
      if (routeVal) routeVal.textContent = "A1 → A2";
      if (meterFill) {
        meterFill.style.width = `${Math.max(18, k * 100)}%`;
        meterFill.style.background = "linear-gradient(90deg, #2e6196, #f59e0b 48%, #b34b54 100%)";
      }
      if (liveDot) {
        liveDot.style.background = "#b34b54";
        liveDot.style.boxShadow = "0 0 0 5px rgba(179, 75, 84, 0.22)";
      }
      if (syncArch) renderArchStage("m3", true);
    }
  }

  if (slider) {
    slider.addEventListener("input", () => {
      presetChips.forEach((c) => c.classList.remove("active"));
      updateCNBDF(false);
    });
  }
  if (outageChk) {
    outageChk.addEventListener("change", () => {
      presetChips.forEach((c) => c.classList.remove("active"));
      updateCNBDF(true);
    });
  }
  presetChips.forEach((chip) => {
    chip.addEventListener("click", () => {
      presetChips.forEach((c) => c.classList.remove("active"));
      chip.classList.add("active");
      if (slider) slider.value = chip.dataset.delta || "0.18";
      if (outageChk) outageChk.checked = chip.dataset.avail === "0";
      updateCNBDF(true);
    });
  });
  updateCNBDF(false);

  // ========================================================================
  // 3. INTERACTIVE MULTISPECTRAL CONSTELLATION CANVAS + PARALLAX ORBIT
  // ========================================================================
  const heroEl = document.getElementById("top");
  const canvas = document.getElementById("hero-constellation");
  const orbitBg = document.getElementById("hero-orbit-bg");

  if (canvas && heroEl && !prefersReduced) {
    const ctx = canvas.getContext("2d");
    const COLORS = [
      { r: 46, g: 97, b: 150 },   // Cobalt VIS
      { r: 107, g: 88, b: 155 },  // Violet World State
      { r: 179, g: 75, b: 84 }    // Crimson Thermal IR
    ];
    let cw = 0;
    let ch = 0;
    let dpr = Math.min(window.devicePixelRatio || 1, 2);
    const particles = [];
    const ripples = [];
    const pointer = { x: -9999, y: -9999, active: false };
    let rafId = null;

    function resizeCanvas() {
      const rect = heroEl.getBoundingClientRect();
      cw = rect.width;
      ch = rect.height;
      dpr = Math.min(window.devicePixelRatio || 1, 2);
      canvas.width = Math.round(cw * dpr);
      canvas.height = Math.round(ch * dpr);
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      if (particles.length === 0) {
        const count = Math.min(54, Math.max(26, Math.floor(cw / 26)));
        for (let i = 0; i < count; i++) {
          const col = COLORS[i % COLORS.length];
          particles.push({
            x: Math.random() * cw,
            y: Math.random() * Math.min(ch * 0.56, 460),
            vx: (Math.random() - 0.5) * 0.36,
            vy: (Math.random() - 0.5) * 0.28,
            radius: 1.6 + Math.random() * 2.0,
            col
          });
        }
      }
    }

    resizeCanvas();
    window.addEventListener("resize", resizeCanvas);

    heroEl.addEventListener("mousemove", (e) => {
      const rect = heroEl.getBoundingClientRect();
      pointer.x = e.clientX - rect.left;
      pointer.y = e.clientY - rect.top;
      pointer.active = true;
      if (orbitBg) {
        const nx = (pointer.x / Math.max(1, rect.width) - 0.5) * 22;
        const ny = (pointer.y / Math.max(1, rect.height) - 0.5) * 14;
        orbitBg.style.transform = `translate3d(${nx.toFixed(1)}px, ${ny.toFixed(1)}px, 0)`;
      }
    });

    heroEl.addEventListener("mouseleave", () => {
      pointer.active = false;
      if (orbitBg) orbitBg.style.transform = "translate3d(0, 0, 0)";
    });

    heroEl.addEventListener("click", (e) => {
      if (e.target.closest("a, button, .hero-plinth")) return;
      const rect = heroEl.getBoundingClientRect();
      ripples.push({
        x: e.clientX - rect.left,
        y: e.clientY - rect.top,
        r: 8,
        maxR: 260,
        alpha: 0.48
      });
    });

    function animateConstellation() {
      ctx.clearRect(0, 0, cw, ch);
      const maxY = Math.min(ch * 0.62, 520);

      // Draw expanding click pulse waves
      for (let i = ripples.length - 1; i >= 0; i--) {
        const rp = ripples[i];
        rp.r += 5.2;
        rp.alpha *= 0.955;
        ctx.beginPath();
        ctx.arc(rp.x, rp.y, rp.r, 0, Math.PI * 2);
        ctx.strokeStyle = `rgba(46, 97, 150, ${rp.alpha.toFixed(3)})`;
        ctx.lineWidth = 1.6;
        ctx.stroke();

        // Gently push particles on wave front
        for (const p of particles) {
          const dx = p.x - rp.x;
          const dy = p.y - rp.y;
          const d = Math.hypot(dx, dy);
          if (Math.abs(d - rp.r) < 24 && d > 1) {
            p.vx += (dx / d) * 0.22;
            p.vy += (dy / d) * 0.22;
          }
        }
        if (rp.r > rp.maxR || rp.alpha < 0.02) ripples.splice(i, 1);
      }

      // Update & draw spectral nodes
      for (const p of particles) {
        if (pointer.active) {
          const dx = pointer.x - p.x;
          const dy = pointer.y - p.y;
          const dist = Math.hypot(dx, dy);
          if (dist < 64 && dist > 1) {
            p.vx -= (dx / dist) * 0.055;
            p.vy -= (dy / dist) * 0.055;
          } else if (dist >= 64 && dist < 175) {
            p.vx += (dx / dist) * 0.011;
            p.vy += (dy / dist) * 0.011;
          }
        }
        p.vx *= 0.985;
        p.vy *= 0.985;
        const spd = Math.hypot(p.vx, p.vy);
        if (spd > 1.35) {
          p.vx = (p.vx / spd) * 1.35;
          p.vy = (p.vy / spd) * 1.35;
        }
        if (Math.abs(p.vx) < 0.08) p.vx += (Math.random() - 0.5) * 0.04;
        if (Math.abs(p.vy) < 0.06) p.vy += (Math.random() - 0.5) * 0.04;
        p.x += p.vx;
        p.y += p.vy;

        if (p.x < 10) { p.x = 10; p.vx = Math.abs(p.vx); }
        if (p.x > cw - 10) { p.x = cw - 10; p.vx = -Math.abs(p.vx); }
        if (p.y < 10) { p.y = 10; p.vy = Math.abs(p.vy); }
        if (p.y > maxY) { p.y = maxY; p.vy = -Math.abs(p.vy); }
      }

      // Inter-particle multispectral links
      for (let i = 0; i < particles.length; i++) {
        const a = particles[i];
        for (let j = i + 1; j < particles.length; j++) {
          const b = particles[j];
          const d = Math.hypot(a.x - b.x, a.y - b.y);
          if (d < 130) {
            const alpha = (1 - d / 130) * 0.17;
            ctx.beginPath();
            ctx.moveTo(a.x, a.y);
            ctx.lineTo(b.x, b.y);
            ctx.strokeStyle = `rgba(${a.col.r}, ${a.col.g}, ${a.col.b}, ${alpha.toFixed(3)})`;
            ctx.lineWidth = 0.85;
            ctx.stroke();
          }
        }
        // Cursor synaptic links
        if (pointer.active) {
          const dp = Math.hypot(a.x - pointer.x, a.y - pointer.y);
          if (dp < 175) {
            const alpha = (1 - dp / 175) * 0.36;
            ctx.beginPath();
            ctx.moveTo(a.x, a.y);
            ctx.lineTo(pointer.x, pointer.y);
            ctx.strokeStyle = `rgba(${a.col.r}, ${a.col.g}, ${a.col.b}, ${alpha.toFixed(3)})`;
            ctx.lineWidth = 1.1;
            ctx.stroke();
          }
        }
        ctx.beginPath();
        ctx.arc(a.x, a.y, a.radius, 0, Math.PI * 2);
        ctx.fillStyle = `rgba(${a.col.r}, ${a.col.g}, ${a.col.b}, 0.42)`;
        ctx.fill();
      }

      rafId = requestAnimationFrame(animateConstellation);
    }

    // Pause animation when hero is scrolled completely out of view (saves CPU/battery)
    if ("IntersectionObserver" in window) {
      const heroObs = new IntersectionObserver((entries) => {
        if (entries[0].isIntersecting) {
          if (!rafId) rafId = requestAnimationFrame(animateConstellation);
        } else if (rafId) {
          cancelAnimationFrame(rafId);
          rafId = null;
        }
      }, { threshold: 0.01 });
      heroObs.observe(heroEl);
    } else {
      rafId = requestAnimationFrame(animateConstellation);
    }
  }

  // ========================================================================
  // 4. MAGNETIC BUTTONS + CURSOR SPOTLIGHT + 3D MICRO-TILT ON CARDS
  // ========================================================================
  if (isFinePointer && !prefersReduced) {
    // Magnetic CTA Buttons
    document.querySelectorAll(".cta-row .btn").forEach((btn) => {
      btn.addEventListener("mousemove", (e) => {
        const rect = btn.getBoundingClientRect();
        const dx = (e.clientX - (rect.left + rect.width / 2)) * 0.16;
        const dy = (e.clientY - (rect.top + rect.height / 2)) * 0.22;
        btn.style.transform = `translate3d(${dx.toFixed(1)}px, ${(dy - 2).toFixed(1)}px, 0)`;
      });
      btn.addEventListener("mouseleave", () => {
        btn.style.transform = "";
      });
    });

    // Dynamic Cursor Spotlight on All Cards & Figure Stages
    document.querySelectorAll(".hero-plinth, .card.fig-stage, .stat-card, .paradigm-item, .arch-step-btn").forEach((el) => {
      el.addEventListener("mousemove", (e) => {
        const rect = el.getBoundingClientRect();
        el.style.setProperty("--mx", `${(e.clientX - rect.left).toFixed(1)}px`);
        el.style.setProperty("--my", `${(e.clientY - rect.top).toFixed(1)}px`);
      });
    });

    // Gentle Tactile 3D Micro-Tilt on KPI Cards & Paradigm Cards
    document.querySelectorAll(".stat-card, .paradigm-item").forEach((card) => {
      card.addEventListener("mousemove", (e) => {
        const rect = card.getBoundingClientRect();
        const px = (e.clientX - rect.left) / rect.width - 0.5;
        const py = (e.clientY - rect.top) / rect.height - 0.5;
        const rx = (-py * 7).toFixed(2);
        const ry = (px * 7).toFixed(2);
        card.style.transform = `perspective(760px) rotateX(${rx}deg) rotateY(${ry}deg) translateY(-4px)`;
      });
      card.addEventListener("mouseleave", () => {
        card.style.transform = "";
      });
    });
  }

  // ========================================================================
  // 5. AMBIENT GALLERY CURSOR AURORA (Soft Spectral Glow Behind Cards)
  // ========================================================================
  const cursorAurora = document.getElementById("cursor-aurora");
  const zoomableImgs = Array.from(document.querySelectorAll(".zoomable-fig"));

  if (cursorAurora && isFinePointer && !prefersReduced) {
    let targetX = -999;
    let targetY = -999;
    let curX = -999;
    let curY = -999;
    let auroraVisible = false;

    window.addEventListener("mousemove", (e) => {
      targetX = e.clientX - 260;
      targetY = e.clientY - 260;
      if (!auroraVisible) {
        curX = targetX;
        curY = targetY;
        auroraVisible = true;
        cursorAurora.classList.add("active");
      }
    }, { passive: true });

    document.addEventListener("mouseleave", () => {
      auroraVisible = false;
      cursorAurora.classList.remove("active");
    });

    function tickAurora() {
      if (auroraVisible) {
        curX += (targetX - curX) * 0.12;
        curY += (targetY - curY) * 0.12;
        cursorAurora.style.transform = `translate3d(${curX.toFixed(1)}px, ${curY.toFixed(1)}px, 0)`;
      }
      requestAnimationFrame(tickAurora);
    }
    requestAnimationFrame(tickAurora);
  }

  // ========================================================================
  // 6. HIGH-RESOLUTION FIGURE LIGHTBOX GALLERY (Keyboard ←/→ + Click 2x Zoom)
  // ========================================================================
  const lbModal = document.getElementById("fig-lightbox");
  const lbStage = document.getElementById("lightbox-stage");
  const lbImg = document.getElementById("lightbox-img");
  const lbCap = document.getElementById("lightbox-caption");
  const lbCounter = document.getElementById("lightbox-counter");
  const lbClose = document.getElementById("lightbox-close");
  const lbPrev = document.getElementById("lightbox-prev");
  const lbNext = document.getElementById("lightbox-next");
  let activeGalleryIdx = 0;

  function resetLightboxZoom() {
    if (lbStage) lbStage.classList.remove("zoomed");
    if (lbImg) lbImg.style.transformOrigin = "center center";
  }

  function openLightboxAt(idx) {
    if (!lbModal || !lbImg || zoomableImgs.length === 0) return;
    resetLightboxZoom();
    activeGalleryIdx = (idx + zoomableImgs.length) % zoomableImgs.length;
    const img = zoomableImgs[activeGalleryIdx];
    lbImg.src = img.currentSrc || img.src;
    lbImg.alt = img.alt || "";
    if (lbCap) lbCap.textContent = img.dataset.caption || img.alt || "";
    if (lbCounter) lbCounter.textContent = `${activeGalleryIdx + 1} / ${zoomableImgs.length}`;
    lbModal.classList.add("open");
  }

  function closeLightbox() {
    resetLightboxZoom();
    if (lbModal) lbModal.classList.remove("open");
  }

  if (lbImg && lbStage) {
    lbImg.addEventListener("click", (e) => {
      e.stopPropagation();
      const rect = lbImg.getBoundingClientRect();
      const ox = (((e.clientX - rect.left) / Math.max(1, rect.width)) * 100).toFixed(1);
      const oy = (((e.clientY - rect.top) / Math.max(1, rect.height)) * 100).toFixed(1);
      lbImg.style.transformOrigin = `${ox}% ${oy}%`;
      lbStage.classList.toggle("zoomed");
    });
    lbStage.addEventListener("mousemove", (e) => {
      if (!lbStage.classList.contains("zoomed")) return;
      const rect = lbStage.getBoundingClientRect();
      const ox = (((e.clientX - rect.left) / Math.max(1, rect.width)) * 100).toFixed(1);
      const oy = (((e.clientY - rect.top) / Math.max(1, rect.height)) * 100).toFixed(1);
      lbImg.style.transformOrigin = `${ox}% ${oy}%`;
    });
  }

  zoomableImgs.forEach((img, idx) => {
    img.addEventListener("click", () => openLightboxAt(idx));
  });

  if (lbPrev) lbPrev.addEventListener("click", () => openLightboxAt(activeGalleryIdx - 1));
  if (lbNext) lbNext.addEventListener("click", () => openLightboxAt(activeGalleryIdx + 1));
  if (lbClose) lbClose.addEventListener("click", closeLightbox);
  if (lbModal) {
    lbModal.addEventListener("click", (e) => {
      if (e.target === lbModal) closeLightbox();
    });
  }
  document.addEventListener("keydown", (e) => {
    if (!lbModal || !lbModal.classList.contains("open")) return;
    if (e.key === "Escape") closeLightbox();
    if (e.key === "ArrowLeft") openLightboxAt(activeGalleryIdx - 1);
    if (e.key === "ArrowRight") openLightboxAt(activeGalleryIdx + 1);
  });

  // ========================================================================
  // 7. SCROLL PROGRESS SPECTRUM BAR + SLIDING NAV SCROLL-SPY
  // ========================================================================
  const progressBar = document.getElementById("scroll-progress-bar");
  const navLinksWrap = document.getElementById("nav-links");
  const navIndicator = document.getElementById("nav-indicator");
  const navLinks = Array.from(document.querySelectorAll("#nav-links a[data-sec]"));
  const spySections = navLinks
    .map((a) => ({ link: a, el: document.getElementById(a.dataset.sec) }))
    .filter((item) => item.el);

  function moveNavIndicator(targetLink) {
    if (!navIndicator || !navLinksWrap || !targetLink) return;
    const wrapRect = navLinksWrap.getBoundingClientRect();
    const linkRect = targetLink.getBoundingClientRect();
    if (linkRect.width <= 0) return;
    navIndicator.style.left = `${(linkRect.left - wrapRect.left).toFixed(1)}px`;
    navIndicator.style.width = `${linkRect.width.toFixed(1)}px`;
    navIndicator.style.opacity = "1";
  }

  let activeNavLink = null;
  function updateScrollUI() {
    const docH = document.documentElement.scrollHeight - window.innerHeight;
    const pct = docH > 0 ? Math.min(100, Math.max(0, (window.scrollY / docH) * 100)) : 0;
    if (progressBar) progressBar.style.width = `${pct.toFixed(2)}%`;

    const probeY = window.scrollY + 150;
    let matched = null;
    for (const item of spySections) {
      if (item.el.offsetTop <= probeY) matched = item.link;
    }
    if (matched !== activeNavLink) {
      navLinks.forEach((a) => a.classList.remove("active"));
      activeNavLink = matched;
      if (matched) {
        matched.classList.add("active");
        moveNavIndicator(matched);
      } else if (navIndicator) {
        navIndicator.style.opacity = "0";
      }
    }
  }

  navLinks.forEach((a) => {
    a.addEventListener("mouseenter", () => moveNavIndicator(a));
  });
  if (navLinksWrap) {
    navLinksWrap.addEventListener("mouseleave", () => {
      if (activeNavLink) moveNavIndicator(activeNavLink);
      else if (navIndicator) navIndicator.style.opacity = "0";
    });
  }
  window.addEventListener("scroll", updateScrollUI, { passive: true });
  window.addEventListener("resize", () => {
    if (activeNavLink) moveNavIndicator(activeNavLink);
  });
  updateScrollUI();

  // ========================================================================
  // 8. ANIMATED KPI COUNTERS + GENTLE SCROLL REVEAL
  // ========================================================================
  const counters = Array.from(document.querySelectorAll(".stat-value[data-count-to]"));
  function animateCounter(el) {
    if (el.dataset.counted === "1") return;
    el.dataset.counted = "1";
    const target = parseFloat(el.dataset.countTo);
    const decimals = parseInt(el.dataset.decimals || "0", 10);
    const prefix = el.dataset.prefix || "";
    const suffix = el.dataset.suffix || "";
    if (prefersReduced || isNaN(target)) {
      el.textContent = `${prefix}${target.toFixed(decimals)}${suffix}`;
      return;
    }
    const duration = 900;
    const start = performance.now();
    function tick(now) {
      const t = Math.min(1, (now - start) / duration);
      const eased = 1 - Math.pow(1 - t, 3);
      el.textContent = `${prefix}${(target * eased).toFixed(decimals)}${suffix}`;
      if (t < 1) requestAnimationFrame(tick);
      else el.textContent = `${prefix}${target.toFixed(decimals)}${suffix}`;
    }
    requestAnimationFrame(tick);
  }

  if ("IntersectionObserver" in window && !prefersReduced) {
    const countObs = new IntersectionObserver((entries) => {
      entries.forEach((entry) => {
        if (entry.isIntersecting) {
          animateCounter(entry.target);
          countObs.unobserve(entry.target);
        }
      });
    }, { threshold: 0.25 });
    counters.forEach((el) => countObs.observe(el));

    // Gentle reveal for cards below the fold
    const revealTargets = Array.from(document.querySelectorAll(
      "section .card, section .paradigm-item, section .stat-card, section .cnbdf-playground, section .scope-note"
    ));
    const revealObs = new IntersectionObserver((entries) => {
      entries.forEach((entry) => {
        if (entry.isIntersecting) {
          entry.target.classList.add("is-visible");
          revealObs.unobserve(entry.target);
        }
      });
    }, { threshold: 0.04, rootMargin: "0px 0px 40px 0px" });

    revealTargets.forEach((el) => {
      const r = el.getBoundingClientRect();
      if (r.top < window.innerHeight * 0.95) return; // Already in view: keep visible immediately
      el.classList.add("reveal-ready");
      revealObs.observe(el);
    });
  }

  // ========================================================================
  // 9. ONE-CLICK BIBTEX COPY + MICRO-SPARKLE BURST
  // ========================================================================
  function burstSparks(btn) {
    if (prefersReduced || !btn) return;
    const rect = btn.getBoundingClientRect();
    const cx = rect.left + rect.width / 2;
    const cy = rect.top + rect.height / 2;
    const palette = ["#2e6196", "#6b589b", "#b34b54", "#38bdf8", "#a855f7"];
    for (let i = 0; i < 12; i++) {
      const dot = document.createElement("span");
      dot.className = "copy-spark";
      const ang = (Math.PI * 2 * i) / 12 + (Math.random() - 0.5) * 0.35;
      const dist = 28 + Math.random() * 28;
      dot.style.left = `${cx}px`;
      dot.style.top = `${cy}px`;
      dot.style.background = palette[i % palette.length];
      dot.style.setProperty("--dx", `${(Math.cos(ang) * dist).toFixed(1)}px`);
      dot.style.setProperty("--dy", `${(Math.sin(ang) * dist).toFixed(1)}px`);
      document.body.appendChild(dot);
      setTimeout(() => dot.remove(), 700);
    }
  }

  const copyBtn = document.getElementById("copy-bibtex-btn");
  if (copyBtn) {
    copyBtn.addEventListener("click", () => {
      const text = document.getElementById("bibtex-content").innerText.trim();
      const markCopied = () => {
        copyBtn.textContent = "Copied ✓";
        burstSparks(copyBtn);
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

  // Graceful notice for private-share "Code & Weights" pill when standalone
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

  // ========================================================================
  // 10. PRIVATE OWNER TRAFFIC STATS (HIDDEN BY DEFAULT FOR VISITORS)
  // ========================================================================
  const statsPill = document.getElementById("owner-stats-pill");
  const statsClose = document.getElementById("owner-stats-close");
  const footerLogo = document.getElementById("footer-logo");

  function setStatsVisible(show) {
    if (!statsPill) return;
    statsPill.hidden = !show;
    statsPill.setAttribute("aria-hidden", show ? "false" : "true");
  }

  if (__omnispecRevealStats) {
    setStatsVisible(true);
  }

  window.addEventListener("hashchange", () => {
    if (window.location.hash.toLowerCase() === "#stats") {
      setStatsVisible(true);
      try {
        window.history.replaceState(null, "", window.location.pathname + window.location.search);
      } catch (_) {}
    }
  });

  if (statsClose) {
    statsClose.addEventListener("click", () => setStatsVisible(false));
  }

  // Secret desktop shortcut: Shift + S
  document.addEventListener("keydown", (e) => {
    if (e.shiftKey && !e.metaKey && !e.ctrlKey && !e.altKey && (e.key === "S" || e.key === "s")) {
      const tag = (e.target && e.target.tagName) || "";
      if (tag === "INPUT" || tag === "TEXTAREA") return;
      if (statsPill) setStatsVisible(statsPill.hidden);
    }
  });

  // Secret mobile/desktop gesture: tap footer HKUST(GZ) logo 5 times within 2.5s
  if (footerLogo) {
    let taps = 0;
    let tapTimer = null;
    footerLogo.addEventListener("click", () => {
      taps += 1;
      clearTimeout(tapTimer);
      if (taps >= 5) {
        taps = 0;
        if (statsPill) setStatsVisible(statsPill.hidden);
      } else {
        tapTimer = setTimeout(() => { taps = 0; }, 2500);
      }
    });
  }
});
