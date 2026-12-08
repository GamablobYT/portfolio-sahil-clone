/**
 * Sahil Manchanda — Concept B Dark Editorial DM Portfolio Frontend
 *
 * Features:
 *  - Left Sidebar Knowledge Base drawer with live counts, active highlighting,
 *    collapsible Media & Vibe group, Pixel Sahil 16-bit portrait, and Social Dock
 *  - Full-width right chat canvas with clean avatar-less Sahil dark pills
 *  - Reusable Horizontal Peek Carousel (1 prominent 68% project + peek, 3 vertical
 *    poster cards + peek, 2-row compact music artist carousel, circular < / > arrows)
 *  - Backend-cached `/api/media?q=...&kind=...` poster & artist portrait hydration
 *    (TVMaze, Wikipedia pilicense=any, Deezer Artist API, Wikimedia Commons) + v2 localStorage cache
 *  - Interactive Photo Gallery & Lightbox with Prev/Next, keyboard nav, and circular crop
 *  - Live SSE token-synced jaw-flap lip sync via `window.PixelSahil`
 */

(() => {
  "use strict";

  // -------------------------------------------------------------------------
  // State
  // -------------------------------------------------------------------------
  function createSessionId() {
    if (window.crypto && typeof window.crypto.randomUUID === "function") {
      return window.crypto.randomUUID();
    }
    return `sess_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 10)}`;
  }

  async function readJsonSafe(res) {
    try {
      return await res.json();
    } catch {
      return {};
    }
  }

  const state = {
    sessionId: createSessionId(),
    avatarUrl: "/media/photos/me_main.jfif",
    bio: null,
    premadePrompts: [],
    history: [],
    shownCards: new Set(),
    isStreaming: false,
    turnCounter: 0,
    abortController: null,
    lightboxPhotos: [],
    lightboxIndex: 0,
    lightboxCircleMode: false,
    toastTimer: null,
    appMode: "mock",
    gpuWarm: true,
  };

  // Bumped v3 cache key to invalidate old movie/TV matches (Welcome 2007, Om Shanti Om)
  const MEDIA_CACHE_KEY = "sahil_vibe_media_cache_v3";
  const MEDIA_CACHE_TTL_MS = 7 * 24 * 60 * 60 * 1000;
  const mediaMemCache = new Map();

  function loadMediaStorageCache() {
    try {
      const raw = localStorage.getItem(MEDIA_CACHE_KEY);
      if (!raw) return {};
      const parsed = JSON.parse(raw);
      return parsed && typeof parsed === "object" ? parsed : {};
    } catch {
      return {};
    }
  }

  function getCachedMedia(cacheKey) {
    if (mediaMemCache.has(cacheKey)) return mediaMemCache.get(cacheKey);
    const store = loadMediaStorageCache();
    const entry = store[cacheKey];
    if (entry && Date.now() - (entry.ts || 0) < MEDIA_CACHE_TTL_MS) {
      mediaMemCache.set(cacheKey, entry.data);
      return entry.data;
    }
    return null;
  }

  function setCachedMedia(cacheKey, data) {
    mediaMemCache.set(cacheKey, data);
    try {
      const store = loadMediaStorageCache();
      store[cacheKey] = { ts: Date.now(), data };
      localStorage.setItem(MEDIA_CACHE_KEY, JSON.stringify(store));
    } catch {
      // Ignore storage quota errors
    }
  }

  // -------------------------------------------------------------------------
  // DOM References
  // -------------------------------------------------------------------------
  const dom = {
    leftSidebar: document.getElementById("left-sidebar"),
    sidebarBackdrop: document.getElementById("sidebar-backdrop"),
    btnMobileMenu: document.getElementById("btn-mobile-menu"),
    sidebarName: document.getElementById("sidebar-name"),
    sidebarSubtitle: document.getElementById("sidebar-subtitle"),
    sidebarSocials: document.getElementById("sidebar-socials"),
    modeBadge: document.getElementById("mode-badge"),

    kbNavList: document.getElementById("kb-nav-list"),
    kbVibeGroup: document.getElementById("kb-vibe-group"),
    kbVibeToggle: document.getElementById("kb-vibe-toggle"),

    btnReset: document.getElementById("btn-reset"),
    btnResetMobile: document.getElementById("btn-reset-mobile"),

    chatScroll: document.getElementById("chat-scroll"),
    welcomeView: document.getElementById("welcome-view"),
    welcomeLocation: document.getElementById("welcome-location"),
    welcomeChips: document.getElementById("welcome-chips"),
    chatStream: document.getElementById("chat-stream"),

    quickRailWrap: document.getElementById("quick-rail-wrap"),
    quickRail: document.getElementById("quick-rail"),
    quickRailPrev: document.getElementById("quick-rail-prev"),
    quickRailNext: document.getElementById("quick-rail-next"),
    coldStartBanner: document.getElementById("cold-start-banner"),
    coldStartTimer: document.getElementById("cold-start-timer"),
    chatForm: document.getElementById("chat-form"),
    chatInput: document.getElementById("chat-input"),
    btnSend: document.getElementById("btn-send"),
    burstCounter: document.getElementById("burst-counter"),

    lightbox: document.getElementById("photo-lightbox"),
    lightboxBackdrop: document.getElementById("lightbox-backdrop"),
    lightboxClose: document.getElementById("lightbox-close"),
    lightboxPrev: document.getElementById("lightbox-prev"),
    lightboxNext: document.getElementById("lightbox-next"),
    lightboxCounter: document.getElementById("lightbox-counter"),
    lightboxImg: document.getElementById("lightbox-img"),
    lightboxVideo: document.getElementById("lightbox-video"),
    lightboxCaption: document.getElementById("lightbox-caption"),
    lightboxStory: document.getElementById("lightbox-story"),
    lightboxTags: document.getElementById("lightbox-tags"),
    lightboxCategory: document.getElementById("lightbox-category"),
    lightboxShapeToggle: document.getElementById("lightbox-shape-toggle"),

    toast: document.getElementById("toast"),
  };

  // -------------------------------------------------------------------------
  // Monochrome SVG Icons
  // -------------------------------------------------------------------------
  const ICONS = {
    get_projects:
      '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round"><rect x="3" y="3" width="7" height="7" rx="1.5"/><rect x="14" y="3" width="7" height="7" rx="1.5"/><rect x="14" y="14" width="7" height="7" rx="1.5"/><rect x="3" y="14" width="7" height="7" rx="1.5"/></svg>',
    get_bio:
      '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="8" r="4"/><path d="M5 20a7 7 0 0 1 14 0"/></svg>',
    get_experience:
      '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round"><rect x="2" y="7" width="20" height="14" rx="2"/><path d="M16 7V5a2 2 0 0 0-2-2h-4a2 2 0 0 0-2 2v2"/></svg>',
    get_photos:
      '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round"><rect x="3" y="5" width="18" height="14" rx="2"/><circle cx="8.5" cy="10.5" r="1.5"/><path d="m21 15-4.5-4.5L9 18"/></svg>',
    get_vibe:
      '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round"><path d="M9 18V5l12-2v13"/><circle cx="6" cy="18" r="3"/><circle cx="18" cy="16" r="3"/></svg>',
    get_contact:
      '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round"><path d="M4 4h16c1.1 0 2 .9 2 2v12c0 1.1-.9 2-2 2H4c-1.1 0-2-.9-2-2V6c0-1.1.9-2 2-2z"/><polyline points="22,6 12,13 2,6"/></svg>',
    create_date_invite:
      '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round"><path d="M2 9a3 3 0 0 1 0 6v2a2 2 0 0 0 2 2h16a2 2 0 0 0 2-2v-2a3 3 0 0 1 0-6V7a2 2 0 0 0-2-2H4a2 2 0 0 0-2 2Z"/><path d="M13 5v2"/><path d="M13 17v2"/><path d="M13 11v2"/></svg>',
    play_turing:
      '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"/><path d="M9.09 9a3 3 0 0 1 5.83 1c0 2-3 3-3 3"/><line x1="12" y1="17" x2="12.01" y2="17"/></svg>',
    compare_lora:
      '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round"><rect x="3" y="4" width="7" height="16" rx="1.5"/><rect x="14" y="4" width="7" height="16" rx="1.5"/></svg>',
    ping_sahil:
      '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round"><line x1="22" y1="2" x2="11" y2="13"/><polygon points="22 2 15 22 11 13 2 9 22 2"/></svg>',
    open_guestbook:
      '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round"><path d="M4 19.5A2.5 2.5 0 0 1 6.5 17H20"/><path d="M6.5 2H20v20H6.5A2.5 2.5 0 0 1 4 19.5v-15A2.5 2.5 0 0 1 6.5 2z"/></svg>',
    inspect_pipeline:
      '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round"><polyline points="4 17 10 11 4 5"/><line x1="12" y1="19" x2="20" y2="19"/></svg>',
    external:
      '<svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M7 17 17 7"/><path d="M7 7h10v10"/></svg>',
    reload:
      '<svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M21 12a9 9 0 1 1-9-9c2.52 0 4.93 1 6.74 2.74L21 8"/><path d="M21 3v5h-5"/></svg>',
    rocket:
      '<svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.65" stroke-linecap="round" stroke-linejoin="round"><path d="M4.5 16.5c-1.5 1.26-2 5-2 5s3.74-.5 5-2c.71-.84.7-2.13-.09-2.91a2.18 2.18 0 0 0-2.91-.09z"/><path d="m12 15-3-3a22 22 0 0 1 2-3.95A12.88 12.88 0 0 1 22 2c0 2.72-.78 7.5-6 11a22.35 22.35 0 0 1-4 2z"/><path d="M9 12H4s.55-3.03 2-4c1.62-1.08 5 0 5 0"/><path d="M12 15v5s3.03-.55 4-2c1.08-1.62 0-5 0-5"/></svg>',
    terminal:
      '<svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.65" stroke-linecap="round" stroke-linejoin="round"><polyline points="4 17 10 11 4 5"/><line x1="12" y1="19" x2="20" y2="19"/></svg>',
    copy:
      '<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round"><rect x="9" y="9" width="13" height="13" rx="2"/><path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"/></svg>',
    check:
      '<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polyline points="20 6 9 17 4 12"/></svg>',
    instagram:
      '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round"><rect x="2" y="2" width="20" height="20" rx="5"/><path d="M16 11.37A4 4 0 1 1 12.63 8 4 4 0 0 1 16 11.37z"/><line x1="17.5" y1="6.5" x2="17.51" y2="6.5"/></svg>',
    twitter:
      '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round"><path d="M4 4l11.733 16h4.267l-11.733 -16z"/><path d="M4 20l6.768 -6.768m2.46 -2.46l6.772 -6.772"/></svg>',
    github:
      '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round"><path d="M15 22v-4a4.8 4.8 0 0 0-1-3.5c3 0 6-2 6-5.5.08-1.25-.27-2.48-1-3.5.28-1.15.28-2.35 0-3.5 0 0-1 0-3 1.5-2.64-.5-5.36-.5-8 0C6 2 5 2 5 2c-.3 1.15-.3 2.35 0 3.5A5.403 5.403 0 0 0 4 9c0 3.5 3 5.5 6 5.5-.39.49-.68 1.05-.85 1.65-.17.6-.22 1.23-.15 1.85v4"/><path d="M9 18c-4.51 2-5-2-7-2"/></svg>',
    mail:
      '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round"><path d="M4 4h16c1.1 0 2 .9 2 2v12c0 1.1-.9 2-2 2H4c-1.1 0-2-.9-2-2V6c0-1.1.9-2 2-2z"/><polyline points="22,6 12,13 2,6"/></svg>',
    linkedin:
      '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round"><path d="M16 8a6 6 0 0 1 6 6v7h-4v-7a2 2 0 0 0-2-2 2 2 0 0 0-2 2v7h-4v-7a6 6 0 0 1 6-6z"/><rect x="2" y="9" width="4" height="12"/><circle cx="4" cy="4" r="2"/></svg>',
    globe:
      '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"/><line x1="2" y1="12" x2="22" y2="12"/><path d="M12 2a15.3 15.3 0 0 1 4 10 15.3 15.3 0 0 1-4 10 15.3 15.3 0 0 1-4-10 15.3 15.3 0 0 1 4-10z"/></svg>',
  };

  // -------------------------------------------------------------------------
  // Helpers
  // -------------------------------------------------------------------------
  function esc(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function sleep(ms) {
    return new Promise((resolve) => setTimeout(resolve, ms));
  }

  function parseLinkValue(raw) {
    if (!raw) return null;
    if (typeof raw === "object" && raw.url) {
      return { url: raw.url, note: raw.note || "" };
    }
    const text = String(raw).trim();
    if (!text) return null;
    const match = text.match(/(https?:\/\/[^\s)]+)(?:\s*\(([^)]+)\))?/);
    if (match) {
      return { url: match[1].trim(), note: (match[2] || "").trim() };
    }
    if (/^https?:\/\//i.test(text)) {
      return { url: text, note: "" };
    }
    return null;
  }

  function isPendingDeploymentNote(note) {
    return /soon|coming|deploy/i.test(note || "");
  }

  function shortHandle(url) {
    try {
      const u = new URL(url);
      const path = u.pathname.replace(/\/+$/, "");
      return path && path !== "/" ? `${u.hostname.replace(/^www\./, "")}${path}` : u.hostname.replace(/^www\./, "");
    } catch {
      return url;
    }
  }

  function initialsOf(name) {
    const words = String(name || "")
      .trim()
      .split(/\s+/)
      .filter(Boolean);
    if (!words.length) return "?";
    if (words.length === 1) return words[0].slice(0, 2).toUpperCase();
    return (words[0][0] + words[1][0]).toUpperCase();
  }

  function scrollToBottom(force = false) {
    const el = dom.chatScroll;
    const distanceFromBottom = el.scrollHeight - el.scrollTop - el.clientHeight;
    if (force || distanceFromBottom < 260) {
      requestAnimationFrame(() => {
        el.scrollTo({ top: el.scrollHeight, behavior: "smooth" });
      });
    }
  }

  function showToast(message) {
    clearTimeout(state.toastTimer);
    dom.toast.textContent = message;
    dom.toast.hidden = false;
    state.toastTimer = setTimeout(() => {
      dom.toast.hidden = true;
    }, 2200);
  }

  async function copyToClipboard(text, btnEl) {
    try {
      await navigator.clipboard.writeText(text);
    } catch {
      const temp = document.createElement("textarea");
      temp.value = text;
      temp.style.position = "fixed";
      temp.style.opacity = "0";
      document.body.appendChild(temp);
      temp.select();
      document.execCommand("copy");
      temp.remove();
    }

    showToast(`Copied ${text}`);
    if (btnEl) {
      const originalHtml = btnEl.innerHTML;
      btnEl.classList.add("copied");
      btnEl.innerHTML = `${ICONS.check}<span>Copied</span>`;
      setTimeout(() => {
        btnEl.classList.remove("copied");
        btnEl.innerHTML = originalHtml;
      }, 1700);
    }
  }

  // -------------------------------------------------------------------------
  // Mobile Drawer & Knowledge Base Sidebar Wiring
  // -------------------------------------------------------------------------
  function closeMobileSidebar() {
    dom.leftSidebar.classList.remove("is-open");
    dom.sidebarBackdrop.hidden = true;
  }

  function openMobileSidebar() {
    dom.leftSidebar.classList.add("is-open");
    dom.sidebarBackdrop.hidden = false;
  }

  dom.btnMobileMenu?.addEventListener("click", openMobileSidebar);
  dom.sidebarBackdrop?.addEventListener("click", closeMobileSidebar);

  dom.kbVibeToggle?.addEventListener("click", () => {
    const isOpen = dom.kbVibeGroup.classList.toggle("is-open");
    dom.kbVibeToggle.setAttribute("aria-expanded", String(isOpen));
  });

  function setActiveSidebarItem(kbId) {
    document.querySelectorAll("[data-kb-id]").forEach((el) => {
      el.classList.toggle("is-active", el.getAttribute("data-kb-id") === kbId);
    });
  }

  function mapCardToKbId(cardType, data) {
    if (cardType === "bio") return "bio";
    if (cardType === "projects") return "projects";
    if (cardType === "experience") return "experience";
    if (cardType === "photos") return "photos";
    if (cardType === "contact") return "contact";
    if (cardType === "date_invite") return "date_invite";
    if (cardType === "xray") return "xray";
    if (cardType === "guestbook") return "guestbook";
    if (cardType === "lora_diff") return "lora_diff";
    if (cardType === "ping_sahil") return "ping_sahil";
    if (cardType === "turing_test") return "turing_test";
    if (cardType === "vibe") {
      const sec = data?.section || "all";
      if (sec === "shows") return "vibe-shows";
      if (sec === "games") return "vibe-games";
      if (sec === "music") return "vibe-music";
      if (sec === "likes_dislikes") return "vibe-likes";
      if (sec === "fun_facts") return "vibe-facts";
    }
    return null;
  }

  const INTERACTIVE_WAIT_TOOLS = new Set([
    "create_date_invite",
    "open_guestbook",
    "ping_sahil",
    "play_turing",
    "compare_lora",
  ]);

  dom.kbNavList?.querySelectorAll("[data-tool]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const tool = btn.getAttribute("data-tool");
      const label = btn.getAttribute("data-label") || btn.textContent.trim();
      const kbId = btn.getAttribute("data-kb-id");
      let args = {};
      try {
        const rawArgs = btn.getAttribute("data-args");
        if (rawArgs) args = JSON.parse(rawArgs);
      } catch {
        args = {};
      }
      setActiveSidebarItem(kbId);
      closeMobileSidebar();
      const isInteractiveWait = INTERACTIVE_WAIT_TOOLS.has(tool);
      sendTurn([label], tool, args, {
        silentUser: isInteractiveWait,
        skipVoice: isInteractiveWait,
      });
    });
  });

  // -------------------------------------------------------------------------
  // Config Bootstrapping
  // -------------------------------------------------------------------------
  async function loadConfig() {
    try {
      const res = await fetch("/api/config");
      if (!res.ok) throw new Error("Failed to load config");
      const cfg = await res.json();

      state.bio = cfg.bio || {};
      state.avatarUrl = cfg.avatar_url || "/media/photos/me_main.jfif";
      state.premadePrompts = cfg.premade_prompts || [];

      if (state.bio.full_name && dom.sidebarName) {
        dom.sidebarName.textContent = state.bio.full_name;
      }
      if (dom.sidebarSubtitle) {
        dom.sidebarSubtitle.textContent = state.bio.headline || state.bio.status || "";
      }
      if (state.bio.location && dom.welcomeLocation) {
        dom.welcomeLocation.textContent = `DIRECT MESSAGE // ${state.bio.location.toUpperCase()}`;
      }

      // Dynamic Knowledge Base counts from profile.json
      const counts = cfg.counts || {};
      document.querySelectorAll("[data-count-key]").forEach((el) => {
        const key = el.getAttribute("data-count-key");
        if (typeof counts[key] === "number") {
          el.textContent = String(counts[key]);
        }
      });

      if (cfg.mode) {
        state.appMode = cfg.mode;
      }
      if (cfg.mode && dom.modeBadge) {
        dom.modeBadge.hidden = false;
        if (cfg.mode === "gpu" || cfg.mode === "vllm") {
          dom.modeBadge.textContent = "LIVE LORA";
          dom.modeBadge.classList.add("is-gpu");
        } else {
          dom.modeBadge.textContent = "MOCK";
          dom.modeBadge.classList.remove("is-gpu");
        }
      }

      renderSidebarSocials(cfg.contact || {});
      renderPromptChips(state.premadePrompts);
    } catch (err) {
      console.error(err);
    }
  }

  function renderSidebarSocials(contact) {
    if (!dom.sidebarSocials) return;
    const items = [
      { href: contact.instagram, label: "Instagram", icon: ICONS.instagram, external: true },
      { href: contact.twitter_x, label: "X / Twitter", icon: ICONS.twitter, external: true },
      { href: contact.github, label: "GitHub", icon: ICONS.github, external: true },
      { href: contact.email ? `mailto:${contact.email}` : "", label: "Email", icon: ICONS.mail, external: false },
    ];
    dom.sidebarSocials.innerHTML = "";
    items.forEach(({ href, label, icon, external }) => {
      if (!href) return;
      const a = document.createElement("a");
      a.className = "social-dock-link";
      a.href = href;
      if (external) {
        a.target = "_blank";
        a.rel = "noopener noreferrer";
      }
      a.title = label;
      a.setAttribute("aria-label", label);
      a.innerHTML = icon;
      dom.sidebarSocials.appendChild(a);
    });
  }

  function renderPromptChips(prompts) {
    dom.welcomeChips.innerHTML = "";
    dom.quickRail.innerHTML = "";

    prompts.forEach((p) => {
      const icon = ICONS[p.tool] || ICONS.get_bio;

      // Welcome subtle dark pill chip
      const welcomeBtn = document.createElement("button");
      welcomeBtn.type = "button";
      welcomeBtn.className = "prompt-chip-pill";
      welcomeBtn.innerHTML = `<span class="prompt-chip-pill-icon">${icon}</span><span>${esc(p.label)}</span>`;
      welcomeBtn.addEventListener("click", () => {
        sendTurn([p.label], p.tool, p.args || {});
      });
      dom.welcomeChips.appendChild(welcomeBtn);

      // Persistent dark quick-action rail chip above composer
      const railBtn = document.createElement("button");
      railBtn.type = "button";
      railBtn.className = "quick-rail-btn";
      railBtn.innerHTML = `${icon}<span>${esc(p.label)}</span>`;
      railBtn.addEventListener("click", () => {
        sendTurn([p.label], p.tool, p.args || {});
      });
      dom.quickRail.appendChild(railBtn);
    });
    requestAnimationFrame(updateQuickRailNav);
  }

  function updateQuickRailNav() {
    const rail = dom.quickRail;
    const wrap = dom.quickRailWrap;
    if (!rail || !wrap || wrap.hidden) return;
    const maxScroll = Math.max(0, rail.scrollWidth - rail.clientWidth);
    const hasLeft = rail.scrollLeft > 4;
    const hasRight = maxScroll - rail.scrollLeft > 4;
    wrap.classList.toggle("has-left", hasLeft);
    wrap.classList.toggle("has-right", hasRight);
    if (dom.quickRailPrev) dom.quickRailPrev.hidden = !hasLeft;
    if (dom.quickRailNext) dom.quickRailNext.hidden = !hasRight;
  }

  dom.quickRail?.addEventListener("scroll", updateQuickRailNav, { passive: true });
  dom.quickRailPrev?.addEventListener("click", () => {
    const rail = dom.quickRail;
    if (!rail) return;
    rail.scrollBy({ left: -Math.max(180, rail.clientWidth * 0.65), behavior: "smooth" });
  });
  dom.quickRailNext?.addEventListener("click", () => {
    const rail = dom.quickRail;
    if (!rail) return;
    rail.scrollBy({ left: Math.max(180, rail.clientWidth * 0.65), behavior: "smooth" });
  });
  if (typeof ResizeObserver !== "undefined" && dom.quickRail) {
    new ResizeObserver(updateQuickRailNav).observe(dom.quickRail);
  }

  // -------------------------------------------------------------------------
  // Backend Media Artwork Client (`GET /api/media?q=...&kind=...`)
  // -------------------------------------------------------------------------
  function isGenericVibePhrase(text) {
    const low = String(text || "").trim().toLowerCase();
    return low.startsWith("any ") || low.length > 34;
  }

  async function resolveRichMedia(kind, title) {
    const norm = title.trim().toLowerCase();
    const cacheKey = `${kind}:${norm}`;
    const cached = getCachedMedia(cacheKey);
    if (cached) return cached;

    try {
      const url = `/api/media?q=${encodeURIComponent(title)}&kind=${encodeURIComponent(kind)}`;
      const res = await fetch(url);
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();
      if (data && (data.image || data.description)) {
        setCachedMedia(cacheKey, data);
      }
      return data || { image: null, description: "", meta: "" };
    } catch {
      return {
        image: null,
        description: kind === "games" ? "Video game" : kind === "music" ? "Artist" : "Show / Movie",
        meta: "",
      };
    }
  }

  function hydratePosterCards(containerEl) {
    const cards = containerEl.querySelectorAll("[data-media-title]");
    cards.forEach(async (cardEl) => {
      const kind = cardEl.getAttribute("data-media-kind") || "shows";
      const title = cardEl.getAttribute("data-media-title") || "";
      const artBox = cardEl.querySelector(".poster-art");
      const metaEl = cardEl.querySelector(".poster-meta");
      const descEl = cardEl.querySelector(".poster-desc");

      const info = await resolveRichMedia(kind, title);

      if (artBox) {
        artBox.classList.remove("skeleton");
        if (info.image) {
          const img = document.createElement("img");
          img.className = "poster-img";
          img.alt = title;
          img.loading = "lazy";
          img.referrerPolicy = "no-referrer";
          img.onload = () => img.classList.add("is-loaded");
          img.onerror = () => {
            artBox.innerHTML = `<span class="poster-monogram">${esc(initialsOf(title))}</span>`;
          };
          img.src = info.image;
          artBox.innerHTML = "";
          artBox.appendChild(img);
        } else {
          artBox.innerHTML = `<span class="poster-monogram">${esc(initialsOf(title))}</span>`;
        }
      }

      if (metaEl) {
        if (info.meta) {
          metaEl.textContent = info.meta;
          metaEl.hidden = false;
        } else {
          metaEl.hidden = true;
        }
      }

      if (descEl) {
        descEl.classList.remove("skeleton", "skeleton-line");
        descEl.textContent = info.description || "";
      }
    });
  }

  // -------------------------------------------------------------------------
  // Reusable Horizontal Peek Carousel Component
  // -------------------------------------------------------------------------
  let hoveredCarousel = null;

  function createPeekCarousel({
    title = "",
    variant = "posters",
    twoRow = false,
    adaptiveRows = false,
    single = false,
    slidesHtml = "",
    ariaLabel = "",
  }) {
    const classes = ["peek-carousel", `is-${variant}`];
    if (twoRow) classes.push("is-poster-two-row");
    if (single) classes.push("is-single");

    return `
      <div class="${classes.join(" ")}" data-peek-carousel ${adaptiveRows ? 'data-adaptive-rows="true"' : ""} tabindex="0" aria-label="${esc(ariaLabel || title || "Carousel")}">
        <div class="peek-carousel-bar">
          <span class="peek-carousel-title">${esc(title)}</span>
          <div class="peek-carousel-controls" ${single ? "hidden" : ""}>
            <button type="button" class="peek-arrow-btn" data-carousel-prev aria-label="Scroll left" disabled>&lsaquo;</button>
            <button type="button" class="peek-arrow-btn" data-carousel-next aria-label="Scroll right">&rsaquo;</button>
          </div>
        </div>
        <div class="peek-viewport">
          <div class="peek-track" data-carousel-track>${slidesHtml}</div>
          <div class="peek-fade-left" aria-hidden="true"></div>
          <div class="peek-fade-right" aria-hidden="true"></div>
        </div>
      </div>
    `;
  }

  function wirePeekCarousels(rootEl) {
    rootEl.querySelectorAll("[data-peek-carousel]").forEach((carousel) => {
      const track = carousel.querySelector("[data-carousel-track]");
      const prevBtn = carousel.querySelector("[data-carousel-prev]");
      const nextBtn = carousel.querySelector("[data-carousel-next]");
      if (!track) return;

      const isAdaptive = carousel.getAttribute("data-adaptive-rows") === "true";

      const updateAdaptiveRows = () => {
        if (!isAdaptive) return;
        const count = track.children.length;
        const w = track.clientWidth;
        if (!w || count <= 1) {
          carousel.classList.remove("is-poster-two-row");
          return;
        }
        // Compute columns needed to reach the right edge using deterministic 2-row card width
        // (avoids resize oscillation) — only switch to 2 rows once each row still overflows by >= 1-2 cards!
        const isMobile = window.innerWidth <= 680;
        const twoRowCardW = isMobile ? w * 0.54 : Math.min(230, Math.max(175, w * 0.21));
        const gap = 12;
        const colsToFill = Math.max(1, Math.ceil((w + gap) / (twoRowCardW + gap)));
        // Row cap = colsToFill + 2 (so 1 row reaches past the right edge and scrolls smoothly);
        // only expand to 2 rows when items exceed that AND each row still has >= colsToFill + 1 cards!
        const shouldUseTwoRows = count > colsToFill + 2 && Math.ceil(count / 2) >= colsToFill + 1;
        carousel.classList.toggle("is-poster-two-row", shouldUseTwoRows);
      };

      const updateBounds = () => {
        updateAdaptiveRows();
        const maxScroll = Math.max(0, track.scrollWidth - track.clientWidth);
        const canLeft = track.scrollLeft > 4;
        const canRight = track.scrollLeft < maxScroll - 4;
        carousel.classList.toggle("can-scroll-left", canLeft);
        carousel.classList.toggle("can-scroll-right", canRight);
        if (prevBtn) prevBtn.disabled = !canLeft;
        if (nextBtn) nextBtn.disabled = !canRight;
      };

      const stepScroll = (dir) => {
        const delta = Math.max(260, Math.round(track.clientWidth * 0.72)) * dir;
        track.scrollBy({ left: delta, behavior: "smooth" });
      };

      prevBtn?.addEventListener("click", () => stepScroll(-1));
      nextBtn?.addEventListener("click", () => stepScroll(1));
      track.addEventListener("scroll", updateBounds, { passive: true });

      carousel.addEventListener("mouseenter", () => {
        hoveredCarousel = { carousel, stepScroll };
      });
      carousel.addEventListener("mouseleave", () => {
        if (hoveredCarousel && hoveredCarousel.carousel === carousel) hoveredCarousel = null;
      });
      carousel.addEventListener("keydown", (e) => {
        if (e.key === "ArrowLeft") {
          e.preventDefault();
          stepScroll(-1);
        } else if (e.key === "ArrowRight") {
          e.preventDefault();
          stepScroll(1);
        }
      });

      if (typeof ResizeObserver !== "undefined") {
        const ro = new ResizeObserver(updateBounds);
        ro.observe(track);
      }
      requestAnimationFrame(updateBounds);
      setTimeout(updateBounds, 180);
    });
  }

  document.addEventListener("keydown", (e) => {
    if (!hoveredCarousel || !dom.lightbox.hidden) return;
    const tag = document.activeElement?.tagName;
    if (tag === "TEXTAREA" || tag === "INPUT") return;
    if (document.activeElement?.hasAttribute("data-peek-carousel")) return;
    if (e.key === "ArrowLeft") {
      e.preventDefault();
      hoveredCarousel.stepScroll(-1);
    } else if (e.key === "ArrowRight") {
      e.preventDefault();
      hoveredCarousel.stepScroll(1);
    }
  });

  // -------------------------------------------------------------------------
  // Generative UI Card Renderers (All 6 Card Types)
  // -------------------------------------------------------------------------
  function renderToolCard(cardType, data) {
    const wrap = document.createElement("div");
    wrap.className = "gen-card-wrap";

    let innerHtml = "";
    switch (cardType) {
      case "bio":
        innerHtml = buildBioCard(data);
        break;
      case "projects":
        innerHtml = buildProjectsCard(data);
        break;
      case "experience":
        innerHtml = buildExperienceCard(data);
        break;
      case "photos":
        innerHtml = buildPhotosCard(data);
        break;
      case "vibe":
        innerHtml = buildVibeCard(data);
        break;
      case "contact":
        innerHtml = buildContactCard(data);
        break;
      case "date_invite":
        innerHtml = buildDateInviteCard(data);
        break;
      case "xray":
        innerHtml = buildXrayCard(data);
        break;
      case "guestbook":
        innerHtml = buildGuestbookCard(data);
        break;
      case "lora_diff":
        innerHtml = buildLoraDiffCard(data);
        break;
      case "ping_sahil":
        innerHtml = buildPingSahilCard(data);
        break;
      case "turing_test":
        innerHtml = buildTuringTestCard(data);
        break;
      default:
        return null;
    }

    wrap.innerHTML = innerHtml;
    wireCardInteractions(wrap, cardType, data);
    return wrap;
  }

  function buildBioCard(d) {
    const avatar = d.avatar_url || state.avatarUrl;
    const pills = [
      d.location ? `<span class="pill">${esc(d.location)}</span>` : "",
      d.age_or_year ? `<span class="pill">Age ${esc(d.age_or_year)}</span>` : "",
    ]
      .filter(Boolean)
      .join("");

    return `
      <article class="gen-card">
        <div class="gen-card-header">
          <span class="gen-card-eyebrow">${ICONS.get_bio}<span>PROFILE // BIO</span></span>
          <span class="pill pill-live"><span class="pill-live-dot"></span>Active</span>
        </div>
        <div class="gen-card-body">
          <div class="bio-top">
            <img class="bio-avatar" src="${esc(avatar)}" alt="${esc(d.full_name || "Sahil")}" />
            <div>
              <div class="bio-name-row">
                <h3 class="bio-name">${esc(d.full_name)}</h3>
                ${d.nickname ? `<span class="bio-nickname">aka "${esc(d.nickname)}"</span>` : ""}
              </div>
              ${d.headline ? `<p class="bio-headline">${esc(d.headline)}</p>` : ""}
              <div class="bio-meta-row">${pills}</div>
            </div>
          </div>

          ${d.short_summary ? `<p class="bio-summary">${esc(d.short_summary)}</p>` : ""}

          <div class="bio-rows">
            ${
              d.status
                ? `<div class="bio-info-cell">
                    <span class="bio-cell-label"><span class="pill-live-dot"></span>Current Status</span>
                    <p class="bio-cell-val">${esc(d.status)}</p>
                  </div>`
                : ""
            }
            ${
              d.looking_for
                ? `<div class="bio-info-cell">
                    <span class="bio-cell-label">Open To</span>
                    <p class="bio-cell-val">${esc(d.looking_for)}</p>
                  </div>`
                : ""
            }
          </div>
        </div>
      </article>
    `;
  }

  function buildProjectPreviewMarkup(project) {
    const rawLinks = project.parsed_links || project.links || {};
    const liveParsed = parseLinkValue(rawLinks.live);
    const tutParsed = parseLinkValue(rawLinks.live_tutorial);

    const iframeTabs = [];
    if (liveParsed && !isPendingDeploymentNote(liveParsed.note)) {
      iframeTabs.push({ label: "Main Site", url: liveParsed.url });
    }
    if (tutParsed && !isPendingDeploymentNote(tutParsed.note)) {
      iframeTabs.push({ label: "Tutorial", url: tutParsed.url });
    }

    if (iframeTabs.length > 0) {
      const first = iframeTabs[0];
      const tabsHtml =
        iframeTabs.length > 1
          ? `<div class="mini-tab-group" role="tablist">
              ${iframeTabs
                .map(
                  (t, idx) => `
                    <button
                      type="button"
                      class="mini-tab-btn ${idx === 0 ? "is-active" : ""}"
                      data-preview-url="${esc(t.url)}"
                      role="tab"
                    >${esc(t.label)}</button>
                  `
                )
                .join("")}
            </div>`
          : "";

      return `
        <div class="mini-browser" data-mini-browser>
          <div class="mini-browser-chrome">
            <div class="mini-browser-left">
              <span class="window-dots" aria-hidden="true"><span></span><span></span><span></span></span>
              <span class="mini-url-bar" data-mini-url>${esc(first.url)}</span>
            </div>
            <div class="mini-browser-controls">
              ${tabsHtml}
              <button type="button" class="mini-ctrl-btn" data-mini-reload title="Reload preview" aria-label="Reload preview">
                ${ICONS.reload}
              </button>
              <a class="mini-ctrl-btn" data-mini-open href="${esc(first.url)}" target="_blank" rel="noopener noreferrer">
                <span>Open</span>${ICONS.external}
              </a>
            </div>
          </div>
          <div class="mini-iframe-viewport">
            <iframe
              class="mini-iframe-scaled"
              data-mini-iframe
              src="${esc(first.url)}"
              title="${esc(project.name)} live preview"
              loading="lazy"
              sandbox="allow-scripts allow-same-origin allow-popups allow-forms"
            ></iframe>
          </div>
        </div>
      `;
    }

    if (liveParsed && isPendingDeploymentNote(liveParsed.note)) {
      const host = shortHandle(liveParsed.url);
      return `
        <div class="project-preview-banner banner-deploy">
          <div class="banner-copy">
            <span class="banner-kicker">LAUNCH PAD // PRE-FLIGHT</span>
            <p class="banner-title">Deploying soon to ${esc(host)}</p>
            <p class="banner-sub">${esc(liveParsed.note || "3D rocket launch environment in progress")}</p>
          </div>
          <div class="banner-graphic" aria-hidden="true">${ICONS.rocket}</div>
        </div>
      `;
    }

    if (project.id === "ai-clone-portfolio" || /clone/i.test(project.name || "")) {
      return `
        <div class="project-preview-banner banner-clone">
          <div class="banner-copy">
            <span class="banner-kicker"><span class="pill-live-dot"></span>ACTIVE SESSION</span>
            <p class="banner-title">Live right here &mdash; you're talking to it</p>
            <p class="banner-sub">Stage 1 Tool Router &rarr; Stage 2 Gemma 4 12B Voice LoRA &rarr; Generative UI</p>
          </div>
          <div class="banner-graphic" aria-hidden="true">${ICONS.terminal}</div>
        </div>
      `;
    }

    if (project.image_url) {
      return `<img class="project-banner" src="${esc(project.image_url)}" alt="${esc(project.name)}" loading="lazy" />`;
    }
    return "";
  }

  function buildProjectsCard(d) {
    // Order live preview project (Far Lantern) first when browsing multiple so the flagship live preview opens prominently!
    const rawProjects = d.projects || [];
    const projects = rawProjects.slice().sort((a, b) => {
      const aLive = a.id === "ai-game-farlantern" ? 0 : a.id === "deploy-button" ? 1 : 2;
      const bLive = b.id === "ai-game-farlantern" ? 0 : b.id === "deploy-button" ? 1 : 2;
      return aLive - bLive;
    });

    const itemsHtml = projects
      .map((p) => {
        const isLive = /live/i.test(p.status || "");
        const statusClass = isLive ? "pill-live" : "pill-accent";
        const statusDot = isLive ? '<span class="pill-live-dot"></span>' : "";

        const linkLabels = {
          live: "Live Site",
          live_tutorial: "Try Tutorial",
          github: "GitHub",
        };

        const rawLinks = p.parsed_links || p.links || {};
        const linkButtons = Object.entries(rawLinks)
          .map(([key, val]) => {
            const parsed = parseLinkValue(val);
            if (!parsed) return "";
            const label = linkLabels[key] || key.replace(/_/g, " ");
            const primaryCls = key === "live_tutorial" || key === "live" ? "link-btn-primary" : "";
            const noteHtml = parsed.note ? `<span class="link-note">(${esc(parsed.note)})</span>` : "";
            return `
              <a class="link-btn ${primaryCls}" href="${esc(parsed.url)}" target="_blank" rel="noopener noreferrer">
                <span>${esc(label)}</span>${ICONS.external}
              </a>${noteHtml}
            `;
          })
          .filter(Boolean)
          .join("");

        const highlightsHtml =
          p.highlights && p.highlights.length
            ? `<ul class="editorial-list">${p.highlights.map((h) => `<li>${esc(h)}</li>`).join("")}</ul>`
            : "";

        const stackHtml =
          p.tech_stack && p.tech_stack.length
            ? `<div class="pill-row">${p.tech_stack.map((t) => `<span class="pill">${esc(t)}</span>`).join("")}</div>`
            : "";

        return `
          <div class="project-slide">
            ${buildProjectPreviewMarkup(p)}
            <div class="project-head">
              <div class="project-title-group">
                <h3 class="project-name">${esc(p.name)}</h3>
                ${p.year ? `<span class="project-year">${esc(p.year)}</span>` : ""}
              </div>
              ${p.status ? `<span class="pill ${statusClass}">${statusDot}${esc(p.status)}</span>` : ""}
            </div>
            ${p.tagline ? `<p class="project-tagline">${esc(p.tagline)}</p>` : ""}
            ${p.description ? `<p class="project-desc">${esc(p.description)}</p>` : ""}
            ${p.why_i_built_it ? `<p class="project-why"><strong>Why I built it:</strong> ${esc(p.why_i_built_it)}</p>` : ""}
            ${
              p.my_honest_take
                ? `<div class="honest-take">
                    <span class="honest-take-label">Honest Take</span>
                    <p class="honest-take-text">${esc(p.my_honest_take)}</p>
                  </div>`
                : ""
            }
            ${highlightsHtml}
            <div class="project-footer">
              ${stackHtml}
              ${linkButtons ? `<div class="project-links">${linkButtons}</div>` : ""}
            </div>
          </div>
        `;
      })
      .join("");

    const carouselHtml = createPeekCarousel({
      title: projects.length > 1 ? "Use arrows or swipe to browse" : "Featured Preview",
      variant: "projects",
      single: projects.length <= 1,
      slidesHtml: itemsHtml,
      ariaLabel: "Projects carousel",
    });

    return `
      <article class="gen-card">
        <div class="gen-card-header">
          <span class="gen-card-eyebrow">${ICONS.get_projects}<span>PROJECTS</span></span>
          <span class="gen-card-count">${projects.length} ${projects.length === 1 ? "project" : "projects"}</span>
        </div>
        <div class="gen-card-body">${carouselHtml}</div>
      </article>
    `;
  }

  function buildExperienceCard(d) {
    const expList = d.experience || [];
    const eduList = d.education || [];
    const skills = d.skills || {};

    const expHtml = expList
      .map(
        (e) => `
          <div class="timeline-item">
            <span class="timeline-dot"></span>
            <div class="timeline-head">
              <h4 class="timeline-role">${esc(e.role)} <span class="timeline-company">@ ${esc(e.company)}</span></h4>
              <span class="timeline-period">${esc(e.period)}</span>
            </div>
            ${e.location ? `<p class="timeline-location">${esc(e.location)}</p>` : ""}
            ${e.summary ? `<p class="timeline-summary">${esc(e.summary)}</p>` : ""}
            ${
              e.highlights && e.highlights.length
                ? `<ul class="editorial-list">${e.highlights.map((h) => `<li>${esc(h)}</li>`).join("")}</ul>`
                : ""
            }
            ${
              e.tech_stack && e.tech_stack.length
                ? `<div class="pill-row">${e.tech_stack.map((t) => `<span class="pill">${esc(t)}</span>`).join("")}</div>`
                : ""
            }
          </div>
        `
      )
      .join("");

    const eduHtml = eduList
      .map(
        (ed) => `
          <div class="timeline-item">
            <span class="timeline-dot"></span>
            <div class="timeline-head">
              <h4 class="timeline-role">${esc(ed.degree)}</h4>
              <span class="timeline-period">${esc(ed.period)}</span>
            </div>
            <p class="timeline-location">${esc(ed.institution)}</p>
            ${
              ed.highlights && ed.highlights.length
                ? `<ul class="editorial-list">${ed.highlights.map((h) => `<li>${esc(h)}</li>`).join("")}</ul>`
                : ""
            }
          </div>
        `
      )
      .join("");

    const skillGroups = [
      { key: "languages", title: "Languages" },
      { key: "frameworks_and_tools", title: "Frameworks & Tools" },
      { key: "ml_and_ai", title: "ML & AI" },
      { key: "currently_learning", title: "Currently Learning" },
    ]
      .filter((g) => (skills[g.key] || []).length > 0)
      .map(
        (g) => `
          <div class="skill-group">
            <h5 class="skill-group-title">${esc(g.title)}</h5>
            <div class="pill-row">
              ${(skills[g.key] || [])
                .map((s) => `<span class="pill ${g.key === "currently_learning" ? "pill-accent" : ""}">${esc(s)}</span>`)
                .join("")}
            </div>
          </div>
        `
      )
      .join("");

    return `
      <article class="gen-card">
        <div class="gen-card-header">
          <span class="gen-card-eyebrow">${ICONS.get_experience}<span>EXPERIENCE &amp; STACK</span></span>
          <span class="gen-card-count">${expList.length} roles</span>
        </div>
        <div class="gen-card-body">
          <div class="exp-section">
            <h4 class="section-heading">Work History</h4>
            <div class="timeline">${expHtml}</div>
          </div>
          ${
            eduHtml
              ? `<div class="exp-section">
                  <h4 class="section-heading">Education</h4>
                  <div class="timeline">${eduHtml}</div>
                </div>`
              : ""
          }
          ${
            skillGroups
              ? `<div class="exp-section">
                  <h4 class="section-heading">Technical Stack</h4>
                  <div class="skills-grid">${skillGroups}</div>
                </div>`
              : ""
          }
        </div>
      </article>
    `;
  }

  function isVideoMedia(item) {
    if (!item) return false;
    if (item.media_type === "video") return true;
    return /\.(mp4|webm|mov|m4v|ogg)(\?|$)/i.test(item.url || "");
  }

  function buildPhotosCard(d) {
    const photos = d.photos || [];
    const tilesHtml = photos
      .map((p, idx) => {
        const isCircle = p.preferred_shape === "circle";
        const isVideo = isVideoMedia(p);
        let frameHtml;
        if (isVideo) {
          frameHtml = `
            <div class="photo-frame-default photo-frame-video">
              <video class="photo-img-default photo-video-thumb" src="${esc(p.url)}#t=0.1" muted playsinline loop preload="metadata"></video>
              <span class="video-badge" aria-hidden="true">
                <svg width="10" height="10" viewBox="0 0 24 24" fill="currentColor"><polygon points="6 4 20 12 6 20 6 4"/></svg>
                <span>VIDEO</span>
              </span>
              <span class="photo-hover-hint">Play</span>
            </div>
          `;
        } else if (isCircle) {
          frameHtml = `
            <div class="photo-frame-circle">
              <img class="photo-img-circle" src="${esc(p.url)}" alt="${esc(p.caption)}" loading="lazy" />
              <span class="circle-crop-tag">Circle Crop</span>
              <span class="photo-hover-hint">Expand</span>
            </div>
          `;
        } else {
          frameHtml = `
            <div class="photo-frame-default">
              <img class="photo-img-default" src="${esc(p.url)}" alt="${esc(p.caption)}" loading="lazy" />
              <span class="photo-hover-hint">Expand</span>
            </div>
          `;
        }

        return `
          <button type="button" class="photo-tile" data-photo-idx="${idx}" aria-label="View ${isVideo ? "video" : "photo"}: ${esc(p.caption)}">
            ${frameHtml}
            <div class="photo-meta">
              <p class="photo-caption">${esc(p.caption)}</p>
              ${p.story ? `<p class="photo-story">${esc(p.story)}</p>` : ""}
            </div>
          </button>
        `;
      })
      .join("");

    const carouselHtml = createPeekCarousel({
      title: "Click any photo to open gallery lightbox",
      variant: "photos",
      single: photos.length <= 1,
      slidesHtml: tilesHtml,
      ariaLabel: "Photos carousel",
    });

    return `
      <article class="gen-card">
        <div class="gen-card-header">
          <span class="gen-card-eyebrow">${ICONS.get_photos}<span>PHOTO GALLERY</span></span>
          <span class="gen-card-count">${photos.length} photos</span>
        </div>
        <div class="gen-card-body">${carouselHtml}</div>
      </article>
    `;
  }

  function buildPosterMediaSection(title, kind, items, { square = false, twoRow = false } = {}) {
    if (!items || !items.length) return "";
    const concrete = items.filter((item) => !isGenericVibePhrase(item));
    const phrases = items.filter((item) => isGenericVibePhrase(item));

    const cardsHtml = concrete
      .map(
        (name) => `
          <div class="poster-card ${square ? "is-square" : ""}" data-media-kind="${esc(kind)}" data-media-title="${esc(name)}">
            <div class="poster-art skeleton" aria-hidden="true"></div>
            <div class="poster-body">
              <div class="poster-head">
                <p class="poster-title" title="${esc(name)}">${esc(name)}</p>
              </div>
              <span class="poster-meta" hidden></span>
              <p class="poster-desc skeleton skeleton-line">&nbsp;</p>
            </div>
          </div>
        `
      )
      .join("");

    const carouselHtml = cardsHtml
      ? createPeekCarousel({
          title,
          variant: "posters",
          twoRow: false,
          adaptiveRows: true,
          single: concrete.length <= 1,
          slidesHtml: cardsHtml,
          ariaLabel: `${title} carousel`,
        })
      : `<h4 class="section-heading">${esc(title)}</h4>`;

    const phrasesHtml = phrases.length
      ? `<div class="vibe-phrase-row">
          ${phrases
            .map(
              (ph) =>
                `<span class="vibe-phrase-chip"><span class="vibe-phrase-dot"></span>${esc(ph)}</span>`
            )
            .join("")}
        </div>`
      : "";

    return `
      <div class="media-section">
        ${carouselHtml}
        ${phrasesHtml}
      </div>
    `;
  }

  function buildVibeCard(d) {
    const ci = d.currently_into || {};
    const likes = d.likes || [];
    const dislikes = d.dislikes || [];
    const games = ci.games || [];
    const shows = ci.shows_or_movies || [];
    const music = ci.music || [];
    const obsessions = ci.obsessions || [];
    const funFacts = d.fun_facts || [];
    const hotTakes = d.hot_takes || [];

    const headerTitle = (d.section_title || "Vibe & Interests").toUpperCase();
    const hasLikesSplit = likes.length > 0 || dislikes.length > 0;

    const factsSlidesHtml = funFacts
      .map(
        (fact, i) => `
          <div class="fun-fact-row">
            <span class="fun-fact-num">${String(i + 1).padStart(2, "0")}</span>
            <p class="fun-fact-text">${esc(fact)}</p>
          </div>
        `
      )
      .join("");

    const factsSectionHtml = funFacts.length
      ? `<div class="media-section">
          ${createPeekCarousel({
            title: "Fun Facts",
            variant: "facts",
            single: funFacts.length <= 1,
            slidesHtml: factsSlidesHtml,
            ariaLabel: "Fun facts carousel",
          })}
        </div>`
      : "";

    return `
      <article class="gen-card">
        <div class="gen-card-header">
          <span class="gen-card-eyebrow">${ICONS.get_vibe}<span>${esc(headerTitle)}</span></span>
          <span class="gen-card-count">${d.section && d.section !== "all" ? "Focused View" : "Off the clock"}</span>
        </div>
        <div class="gen-card-body">
          ${
            hasLikesSplit
              ? `<div class="vibe-split">
                  ${
                    likes.length
                      ? `<div class="vibe-panel">
                          <h5 class="vibe-panel-title is-likes">Likes</h5>
                          <div class="pill-row">${likes.map((l) => `<span class="pill">${esc(l)}</span>`).join("")}</div>
                        </div>`
                      : ""
                  }
                  ${
                    dislikes.length
                      ? `<div class="vibe-panel">
                          <h5 class="vibe-panel-title is-dislikes">Dislikes</h5>
                          <div class="pill-row">${dislikes.map((dl) => `<span class="pill pill-dislike">${esc(dl)}</span>`).join("")}</div>
                        </div>`
                      : ""
                  }
                </div>`
              : ""
          }

          ${buildPosterMediaSection("Shows & Movies", "shows", shows, { square: false })}
          ${buildPosterMediaSection("Games", "games", games, { square: false })}
          ${buildPosterMediaSection("Music Rotation", "music", music, { square: true, twoRow: true })}

          ${
            obsessions.length
              ? `<div class="media-section">
                  <h4 class="section-heading">Current Obsessions</h4>
                  <div class="pill-row">${obsessions.map((o) => `<span class="pill pill-accent">${esc(o)}</span>`).join("")}</div>
                </div>`
              : ""
          }

          ${factsSectionHtml}

          ${
            hotTakes.length
              ? `<h4 class="section-heading" style="margin-top:14px">Hot Takes</h4>
                 <ul class="editorial-list">${hotTakes.map((t) => `<li>${esc(t)}</li>`).join("")}</ul>`
              : ""
          }
        </div>
      </article>
    `;
  }

  function buildContactCard(d) {
    const emails = [
      { label: "Primary Email", value: d.email },
      { label: "Alternate Email", value: d.email_alternate },
    ].filter((e) => e.value);

    const emailHtml = emails
      .map(
        (e) => `
          <div class="email-row">
            <div class="email-left">
              <span class="email-tag">${esc(e.label)}</span>
              <a class="email-address" href="mailto:${esc(e.value)}">${esc(e.value)}</a>
            </div>
            <div class="email-actions">
              <button type="button" class="btn-copy" data-copy-email="${esc(e.value)}">
                ${ICONS.copy}<span>Copy</span>
              </button>
            </div>
          </div>
        `
      )
      .join("");

    const socialLinks = [
      { key: "instagram", name: "Instagram", icon: ICONS.instagram, primary: true },
      { key: "twitter_x", name: "X / Twitter", icon: ICONS.twitter },
      { key: "github", name: "GitHub", icon: ICONS.github },
      { key: "linkedin", name: "LinkedIn", icon: ICONS.linkedin },
      { key: "website", name: "Far Lantern", icon: ICONS.globe },
      { key: "website_2", name: "Deploy Button", icon: ICONS.globe },
      { key: "resume_url", name: "Resume", icon: ICONS.external },
    ]
      .filter((s) => d[s.key])
      .map((s) => {
        const parsed = parseLinkValue(d[s.key]) || { url: d[s.key], note: "" };
        return `
          <a class="contact-link-tile ${s.primary ? "is-primary" : ""}" href="${esc(parsed.url)}" target="_blank" rel="noopener noreferrer">
            <span class="contact-link-left">
              <span class="contact-link-icon">${s.icon}</span>
              <span>
                <span class="contact-link-name">${esc(s.name)}</span>
                <span class="contact-link-handle">${esc(shortHandle(parsed.url))}</span>
              </span>
            </span>
            <span class="kb-icon">${ICONS.external}</span>
          </a>
        `;
      })
      .join("");

    return `
      <article class="gen-card">
        <div class="gen-card-header">
          <span class="gen-card-eyebrow">${ICONS.get_contact}<span>CONTACT &amp; LINKS</span></span>
          <span class="gen-card-count">Direct</span>
        </div>
        <div class="gen-card-body">
          ${d.preferred_way_to_reach_me ? `<p class="contact-preferred">${esc(d.preferred_way_to_reach_me)}</p>` : ""}
          ${emailHtml ? `<div class="contact-emails">${emailHtml}</div>` : ""}
          ${socialLinks ? `<div class="contact-links-grid">${socialLinks}</div>` : ""}
        </div>
      </article>
    `;
  }

  // -------------------------------------------------------------------------
  // GenUI Card 1: Holographic date.sahil.gg Date Pass (inspired by GachaDateTicket)
  // -------------------------------------------------------------------------
  function renderDateTicketInner(d) {
    const isReady = d.status === "ready" && d.target_username;
    const handleLabel = isReady ? `@${d.target_username}` : "@you";
    const sahilAvatar = d.sahil_avatar_url || "/media/photos/me_main.jfif";
    const targetAvatar = isReady && d.avatar_preview_url
      ? `<img class="date-ticket-av date-ticket-av-guest" src="${esc(d.avatar_preview_url)}" alt="${esc(handleLabel)}" />`
      : `<span class="date-ticket-av date-ticket-av-guest date-ticket-av-placeholder">?</span>`;
    const activityLine = d.suggested_activity || "Coffee, arcade, horror movie, or Sahil improvises";
    const avatarBadge = isReady
      ? (d.avatar_source === "pixel_fallback" ? "16-bit pixel avatar" : "IG pfp snapshotted")
      : "awaiting @handle";

    return `
      <div class="date-ticket-shell" data-date-ticket-shell>
        <div class="date-ticket-foil">
          <span class="date-ticket-notch is-left" aria-hidden="true"></span>
          <span class="date-ticket-notch is-right" aria-hidden="true"></span>

          <div class="date-ticket-head">
            <div>
              <p class="date-ticket-title">DATE PASS</p>
              <p class="date-ticket-jp" lang="ja">デートパス · 小さな予定</p>
            </div>
            <div class="date-ticket-tagline">
              <p>one tiny adventure</p>
              <p>expect mild awkwardness</p>
            </div>
          </div>

          <div class="date-ticket-mid">
            <div class="date-ticket-suspects">
              <div class="date-ticket-avatars">
                <img class="date-ticket-av" src="${esc(sahilAvatar)}" alt="Sahil" />
                ${targetAvatar}
              </div>
              <p class="date-ticket-kicker">the suspects</p>
              <p class="date-ticket-names">Sahil / ${esc(handleLabel)}</p>
            </div>
            <div class="date-ticket-meta">
              <p class="date-ticket-kicker">invite status</p>
              <p class="date-ticket-val">${isReady ? (d.bridge_mode === "live" ? "Signed &amp; Live" : "Ready on date.sahil.gg") : "Drop @handle below"}</p>
              <p class="date-ticket-kicker" style="margin-top:8px">avatar sync</p>
              <p class="date-ticket-val">${esc(avatarBadge)}</p>
            </div>
          </div>

          <div class="date-ticket-foot">
            <div class="date-ticket-foot-copy">
              <p class="date-ticket-activity">${esc(activityLine)}</p>
              <p class="date-ticket-sub">via sahil.gg &rarr; date.sahil.gg</p>
            </div>
            <div class="date-ticket-stamp">SP<br/>2026</div>
          </div>
        </div>
      </div>
    `;
  }

  function renderDateInviteFooter(d) {
    const isReady = d.status === "ready" && d.invite_url;
    if (isReady) {
      return `
        <div class="date-invite-actions">
          <button type="button" class="gen-btn-secondary" data-copy-invite="${esc(d.invite_url)}">
            ${ICONS.copy}<span>Copy Invite Link</span>
          </button>
          <a class="gen-btn-primary" href="${esc(d.invite_url)}" target="_blank" rel="noopener noreferrer">
            <span>Open on date.sahil.gg</span>${ICONS.external}
          </a>
        </div>
      `;
    }
    return `
      <form class="date-invite-form" data-date-invite-form>
        <div class="date-input-wrap">
          <span class="date-input-at">@</span>
          <input
            type="text"
            name="username"
            class="date-input"
            placeholder="your_instagram_handle"
            autocomplete="off"
            maxlength="30"
            required
          />
        </div>
        <button type="submit" class="gen-btn-primary" data-date-submit>Mint Date Pass</button>
      </form>
      <p class="date-invite-hint" data-date-hint>Auto-grabs your public IG pfp (or generates a matching 16-bit pixel avatar) &amp; mints a unique link.</p>
    `;
  }

  function buildDateInviteCard(d) {
    return `
      <article class="gen-card gen-card-date" data-date-card>
        <div class="gen-card-header">
          <span class="gen-card-eyebrow">${ICONS.sparkles}<span>DATE.SAHIL.GG // INVITE PASS</span></span>
          <span class="gen-card-count" data-date-badge>${d.status === "ready" ? "Minted" : "Interactive"}</span>
        </div>
        <div class="gen-card-body">
          <div data-date-ticket-slot>${renderDateTicketInner(d)}</div>
          <div data-date-footer-slot>${renderDateInviteFooter(d)}</div>
        </div>
      </article>
    `;
  }

  // -------------------------------------------------------------------------
  // GenUI Card 2: 2-Stage LoRA X-Ray Pipeline Inspector
  // -------------------------------------------------------------------------
  function buildXrayCard(d) {
    const s1 = d.stage1 || {};
    const s2 = d.stage2 || {};
    const jsonStr = JSON.stringify(s1.raw_json || { tools: [], reaction: null }, null, 2);
    const latency = typeof s1.latency_ms === "number" ? `${s1.latency_ms}ms` : "live";

    return `
      <article class="gen-card">
        <div class="gen-card-header">
          <span class="gen-card-eyebrow">${ICONS.terminal}<span>2-STAGE LORA X-RAY // LIVE TRACE</span></span>
          <span class="gen-card-count">${esc(latency)} router</span>
        </div>
        <div class="gen-card-body">
          <div class="xray-grid">
            <div class="xray-stage">
              <div class="xray-stage-top">
                <span class="xray-stage-title">${esc(s1.title || "Stage 1 · Base Router")}</span>
                <span class="pill">adapter OFF</span>
              </div>
              <p class="xray-meta">${esc(s1.model || "google/gemma-4-12B-it")} · <code>disable_adapter()</code></p>
              <pre class="xray-code"><code>${esc(jsonStr)}</code></pre>
            </div>

            <div class="xray-stage is-lora">
              <div class="xray-stage-top">
                <span class="xray-stage-title">${esc(s2.title || "Stage 2 · Sahil Voice LoRA")}</span>
                <span class="pill pill-live"><span class="pill-live-dot"></span>adapter ON</span>
              </div>
              <p class="xray-meta">r=${esc(String(s2.lora_rank || 16))} · &alpha;=${esc(String(s2.lora_alpha || 32))} · ${esc(s2.quantization || "4-bit NF4")}</p>
              <dl class="xray-stats">
                <div><dt>Training Corpus</dt><dd>${esc(String(s2.training_sessions || 4845))} sessions (2024+ DMs)</dd></div>
                <div><dt>Grounded Mix</dt><dd>${esc(String(s2.grounded_pct || 7.93))}% portfolio &lt;context&gt;</dd></div>
                <div><dt>Mask Parity</dt><dd>${esc(s2.mask_parity || "100% exact Gemma 4 parity")}</dd></div>
              </dl>
            </div>
          </div>

          <div class="xray-foot">
            <div class="pill-row">
              ${(d.tech_stack || []).slice(0, 6).map((t) => `<span class="pill">${esc(t)}</span>`).join("")}
            </div>
            <button type="button" class="btn-copy" data-copy-trace="${esc(jsonStr)}">
              ${ICONS.copy}<span>Copy JSON</span>
            </button>
          </div>
        </div>
      </article>
    `;
  }

  // -------------------------------------------------------------------------
  // GenUI Card 3: SQLite Guestbook Card
  // -------------------------------------------------------------------------
  function formatGuestbookTime(iso) {
    if (!iso) return "";
    try {
      const dt = new Date(iso);
      return dt.toLocaleDateString(undefined, { month: "short", day: "numeric" });
    } catch {
      return "";
    }
  }

  function renderGuestbookEntriesHtml(entries) {
    if (!entries || !entries.length) {
      return `<p class="guestbook-empty">No notes yet — be the first to sign Sahil's guestbook.</p>`;
    }
    return entries
      .map(
        (e) => `
          <div class="gb-entry">
            <div class="gb-entry-top">
              <div class="gb-entry-who">
                <span class="gb-entry-name">${esc(e.name)}</span>
                ${e.handle ? `<span class="gb-entry-handle">@${esc(e.handle)}</span>` : ""}
              </div>
              <div class="gb-entry-meta">
                <span class="gb-vibe-tag is-${esc(e.vibe || "vibing")}">${esc(e.vibe || "vibing")}</span>
                <span class="gb-entry-time">${esc(formatGuestbookTime(e.created_at))}</span>
              </div>
            </div>
            <p class="gb-entry-msg">${esc(e.message)}</p>
          </div>
        `
      )
      .join("");
  }

  function buildGuestbookCard(d) {
    const vibes = d.vibes || ["vibing", "dev", "recruiter", "friend", "date"];
    const entries = d.entries || [];
    const total = Number(d.total_count || entries.length || 0);

    return `
      <article class="gen-card">
        <div class="gen-card-header">
          <span class="gen-card-eyebrow">${ICONS.open_guestbook}<span>SAHIL'S GUESTBOOK</span></span>
          <span class="gen-card-count" data-gb-count>${total} ${total === 1 ? "note" : "notes"}</span>
        </div>
        <div class="gen-card-body">
          <form class="gb-form" data-gb-form>
            <div class="gb-form-row">
              <input type="text" name="name" class="gb-input" placeholder="Your name" maxlength="48" required />
              <input type="text" name="handle" class="gb-input" placeholder="@handle (optional)" maxlength="30" />
            </div>
            <div class="gb-vibe-row" data-gb-vibes>
              ${vibes
                .map(
                  (v, idx) =>
                    `<button type="button" class="gb-vibe-pill ${idx === 0 ? "is-active" : ""}" data-vibe="${esc(v)}">${esc(v)}</button>`
                )
                .join("")}
            </div>
            <div class="gb-msg-row">
              <input type="text" name="message" class="gb-input gb-msg-input" placeholder="Leave a quick note for Sahil..." maxlength="280" required />
              <button type="submit" class="gen-btn-primary" data-gb-submit>Sign</button>
            </div>
            <p class="gb-status" data-gb-status hidden></p>
          </form>

          <div class="gb-list" data-gb-list>
            ${renderGuestbookEntriesHtml(entries)}
          </div>
        </div>
      </article>
    `;
  }

  // -------------------------------------------------------------------------
  // GenUI Card 4: Base Gemma 4 vs. Sahil LoRA Live Split Card
  // -------------------------------------------------------------------------
  function renderBubbleLinesHtml(text, bubbleClass = "diff-dm-bubble") {
    const lines = String(text || "")
      .split("\n")
      .map((l) => l.trim())
      .filter(Boolean);
    if (!lines.length) return `<div class="${bubbleClass} is-empty">(empty)</div>`;
    return lines.map((l) => `<div class="${bubbleClass}">${esc(l)}</div>`).join("");
  }

  function buildLoraDiffCard(d) {
    const presets = d.presets || [
      "yo wyd",
      "bhai kya chal raha hai aajkal",
      "wanna watch a movie tonight?",
      "bro i'm so tired today",
    ];
    return `
      <article class="gen-card">
        <div class="gen-card-header">
          <span class="gen-card-eyebrow">${ICONS.terminal}<span>BASE GEMMA 4 VS. SAHIL LORA // LIVE SPLIT</span></span>
          <span class="gen-card-count">1 GPU · 2 passes</span>
        </div>
        <div class="gen-card-body">
          <form class="diff-form" data-diff-form>
            <input
              type="text"
              name="prompt"
              class="gb-input diff-input"
              placeholder="Type any DM to compare Base Gemma 4 vs Sahil LoRA..."
              value="${esc(d.initial_prompt || "")}"
              maxlength="240"
              required
            />
            <button type="submit" class="gen-btn-primary" data-diff-submit>Run Split</button>
          </form>

          <div class="diff-presets" data-diff-presets>
            ${presets.map((p) => `<button type="button" class="diff-preset-pill" data-diff-preset="${esc(p)}">${esc(p)}</button>`).join("")}
          </div>

          <div class="diff-grid" data-diff-results>
            <div class="diff-col">
              <div class="diff-col-head">
                <span class="diff-col-title">Base Gemma 4 12B</span>
                <span class="pill" data-diff-base-meta>adapter OFF</span>
              </div>
              <div class="diff-output" data-diff-base>
                <p class="diff-placeholder">Pick a preset or type a message above to compare.</p>
              </div>
            </div>

            <div class="diff-col is-lora">
              <div class="diff-col-head">
                <span class="diff-col-title">Sahil Voice LoRA</span>
                <span class="pill pill-live" data-diff-lora-meta><span class="pill-live-dot"></span>adapter ON</span>
              </div>
              <div class="diff-output" data-diff-lora>
                <p class="diff-placeholder">Same weights + r=16 DM fine-tune.</p>
              </div>
            </div>
          </div>
        </div>
      </article>
    `;
  }

  // -------------------------------------------------------------------------
  // GenUI Card 5: Ping Real Sahil (Telegram / Discord + SQLite Escalation)
  // -------------------------------------------------------------------------
  function buildPingSahilCard(d) {
    const reasons = d.reasons || [
      { id: "hiring", label: "Hiring / Role" },
      { id: "collab", label: "Startup / Collab" },
      { id: "hello", label: "Just Saying Hi" },
      { id: "date", label: "Hangout / Date" },
    ];
    const defReason = d.default_reason || "hello";
    return `
      <article class="gen-card">
        <div class="gen-card-header">
          <span class="gen-card-eyebrow">${ICONS.get_contact}<span>PING REAL SAHIL // DIRECT ESCALATION</span></span>
          <span class="gen-card-count">${d.webhooks_configured ? "Live Webhook" : "Direct Inbox"}</span>
        </div>
        <div class="gen-card-body">
          <form class="ping-form" data-ping-form>
            <div class="gb-vibe-row" data-ping-reasons>
              ${reasons
                .map(
                  (r) =>
                    `<button type="button" class="gb-vibe-pill ${r.id === defReason ? "is-active" : ""}" data-reason="${esc(r.id)}">${esc(r.label)}</button>`
                )
                .join("")}
            </div>
            <div class="gb-form-row">
              <input type="text" name="name" class="gb-input" placeholder="Your name" maxlength="60" required />
              <input type="text" name="contact" class="gb-input" placeholder="Email, @instagram, or X" maxlength="100" required />
            </div>
            <textarea name="message" class="ping-textarea" rows="2" placeholder="What should real Sahil know?" maxlength="600" required></textarea>
            <div class="ping-foot">
              <label class="ping-check">
                <input type="checkbox" name="include_summary" checked />
                <span>Attach brief summary of this chat</span>
              </label>
              <button type="submit" class="gen-btn-primary" data-ping-submit>Send Ping</button>
            </div>
            <p class="gb-status" data-ping-status hidden></p>
          </form>
        </div>
      </article>
    `;
  }

  // -------------------------------------------------------------------------
  // GenUI Card 6: Curated Safe Mini Turing Test (Spot the Real Sahil)
  // -------------------------------------------------------------------------
  function buildTuringTestCard(d) {
    const total = Number(d.rounds_per_game || 3);
    return `
      <article class="gen-card" data-turing-card data-rounds-total="${total}">
        <div class="gen-card-header">
          <span class="gen-card-eyebrow">${ICONS.sparkles}<span>MINI TURING TEST // SPOT THE REAL SAHIL</span></span>
          <span class="gen-card-count" data-turing-score>Round 1/${total}</span>
        </div>
        <div class="gen-card-body">
          <div data-turing-stage>
            <p class="turing-loading">Generating live LoRA clone reply for Round 1...</p>
          </div>
        </div>
      </article>
    `;
  }

  function wireDateTicketTilt(root) {
    const shell = root.querySelector("[data-date-ticket-shell]");
    if (!shell) return;
    shell.addEventListener("pointermove", (e) => {
      const rect = shell.getBoundingClientRect();
      const px = (e.clientX - rect.left) / rect.width;
      const py = (e.clientY - rect.top) / rect.height;
      const rx = ((0.5 - py) * 12).toFixed(2);
      const ry = ((px - 0.5) * 14).toFixed(2);
      shell.style.setProperty("--rx", `${rx}deg`);
      shell.style.setProperty("--ry", `${ry}deg`);
      shell.style.setProperty("--mx", `${(px * 100).toFixed(1)}%`);
      shell.style.setProperty("--my", `${(py * 100).toFixed(1)}%`);
    });
    shell.addEventListener("pointerleave", () => {
      shell.style.setProperty("--rx", "0deg");
      shell.style.setProperty("--ry", "0deg");
      shell.style.setProperty("--mx", "50%");
      shell.style.setProperty("--my", "50%");
    });
  }

  function wireCardInteractions(wrap, cardType, data) {
    wirePeekCarousels(wrap);

    if (cardType === "projects") {
      wrap.querySelectorAll("[data-mini-browser]").forEach((browser) => {
        const iframe = browser.querySelector("[data-mini-iframe]");
        const urlBar = browser.querySelector("[data-mini-url]");
        const openBtn = browser.querySelector("[data-mini-open]");
        const reloadBtn = browser.querySelector("[data-mini-reload]");
        const tabs = browser.querySelectorAll("[data-preview-url]");

        tabs.forEach((tab) => {
          tab.addEventListener("click", () => {
            const targetUrl = tab.getAttribute("data-preview-url");
            if (!targetUrl || !iframe) return;
            tabs.forEach((t) => t.classList.remove("is-active"));
            tab.classList.add("is-active");
            iframe.src = targetUrl;
            if (urlBar) urlBar.textContent = targetUrl;
            if (openBtn) openBtn.href = targetUrl;
          });
        });

        reloadBtn?.addEventListener("click", () => {
          if (!iframe) return;
          const current = iframe.src;
          iframe.src = "about:blank";
          setTimeout(() => {
            iframe.src = current;
          }, 60);
        });
      });
    }

    if (cardType === "photos") {
      const photos = data.photos || [];
      wrap.querySelectorAll("[data-photo-idx]").forEach((btn) => {
        const vid = btn.querySelector("video.photo-video-thumb");
        if (vid) {
          btn.addEventListener("mouseenter", () => {
            vid.play().catch(() => {});
          });
          btn.addEventListener("mouseleave", () => {
            vid.pause();
          });
        }
        btn.addEventListener("click", () => {
          const idx = Number(btn.getAttribute("data-photo-idx"));
          if (photos[idx]) openLightboxGallery(photos, idx);
        });
      });
    }

    if (cardType === "vibe") {
      hydratePosterCards(wrap);
    }

    if (cardType === "contact") {
      wrap.querySelectorAll("[data-copy-email]").forEach((btn) => {
        btn.addEventListener("click", () => {
          const email = btn.getAttribute("data-copy-email");
          if (email) copyToClipboard(email, btn);
        });
      });
    }

    if (cardType === "date_invite") {
      wireDateTicketTilt(wrap);
      const bindCopy = () => {
        wrap.querySelectorAll("[data-copy-invite]").forEach((btn) => {
          btn.addEventListener("click", () => {
            const url = btn.getAttribute("data-copy-invite");
            if (url) copyToClipboard(url, btn);
          });
        });
      };
      bindCopy();

      const form = wrap.querySelector("[data-date-invite-form]");
      if (form) {
        form.addEventListener("submit", async (e) => {
          e.preventDefault();
          const input = form.querySelector('input[name="username"]');
          const submitBtn = form.querySelector("[data-date-submit]");
          const hint = wrap.querySelector("[data-date-hint]");
          const rawHandle = (input?.value || "").trim().replace(/^@+/, "");
          if (!rawHandle) return;
          if (submitBtn) {
            submitBtn.disabled = true;
            submitBtn.textContent = "Minting...";
          }
          try {
            const res = await fetch("/api/date-invite", {
              method: "POST",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify({
                instagram_username: rawHandle,
                suggested_activity: data.suggested_activity || "",
              }),
            });
            const payload = await readJsonSafe(res);
            if (!res.ok) {
              throw new Error(
                payload.detail ||
                  (res.status === 429 ? "Too many requests — try again shortly." : "Could not mint Date Pass")
              );
            }
            const ticketSlot = wrap.querySelector("[data-date-ticket-slot]");
            const footerSlot = wrap.querySelector("[data-date-footer-slot]");
            const badge = wrap.querySelector("[data-date-badge]");
            if (ticketSlot) ticketSlot.innerHTML = renderDateTicketInner(payload);
            if (footerSlot) footerSlot.innerHTML = renderDateInviteFooter(payload);
            if (badge) badge.textContent = "Minted";
            wireDateTicketTilt(wrap);
            bindCopy();
            sendCardReaction(
              `just minted a date pass for @${payload.target_username || rawHandle}`,
              `[CARD INTERACTION — DATE PASS MINTED]\nThe visitor just entered @${payload.target_username || rawHandle} and minted their holographic date.sahil.gg Date Pass (${payload.invite_url || "https://date.sahil.gg"}). React playfully in 1-2 short casual bubbles (hype them up or tell them to open the link when ready). Do not invent facts.`
            );
          } catch (err) {
            if (hint) {
              hint.textContent = err.message || "Enter a valid Instagram username.";
              hint.classList.add("is-error");
            }
            if (submitBtn) {
              submitBtn.disabled = false;
              submitBtn.textContent = "Mint Date Pass";
            }
          }
        });
      }
    }

    if (cardType === "xray") {
      wrap.querySelectorAll("[data-copy-trace]").forEach((btn) => {
        btn.addEventListener("click", () => {
          const trace = btn.getAttribute("data-copy-trace");
          if (trace) copyToClipboard(trace, btn);
        });
      });
    }

    if (cardType === "guestbook") {
      const form = wrap.querySelector("[data-gb-form]");
      const listEl = wrap.querySelector("[data-gb-list]");
      const countEl = wrap.querySelector("[data-gb-count]");
      const statusEl = wrap.querySelector("[data-gb-status]");
      let activeVibe = "vibing";

      wrap.querySelectorAll("[data-gb-vibes] [data-vibe]").forEach((pill) => {
        pill.addEventListener("click", () => {
          wrap.querySelectorAll("[data-gb-vibes] [data-vibe]").forEach((p) => p.classList.remove("is-active"));
          pill.classList.add("is-active");
          activeVibe = pill.getAttribute("data-vibe") || "vibing";
        });
      });

      form?.addEventListener("submit", async (e) => {
        e.preventDefault();
        const nameVal = (form.querySelector('input[name="name"]')?.value || "").trim();
        const handleVal = (form.querySelector('input[name="handle"]')?.value || "").trim();
        const msgVal = (form.querySelector('input[name="message"]')?.value || "").trim();
        const submitBtn = form.querySelector("[data-gb-submit]");
        if (!nameVal || !msgVal) return;

        if (submitBtn) {
          submitBtn.disabled = true;
          submitBtn.textContent = "Saving...";
        }
        try {
          const res = await fetch("/api/guestbook", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
              name: nameVal,
              handle: handleVal,
              vibe: activeVibe,
              message: msgVal,
            }),
          });
          const payload = await readJsonSafe(res);
          if (!res.ok) {
            throw new Error(
              payload.detail ||
                (res.status === 429 ? "Too many requests — try again shortly." : "Could not sign guestbook")
            );
          }
          if (listEl) listEl.innerHTML = renderGuestbookEntriesHtml(payload.entries || []);
          const total = Number(payload.total_count || 0);
          if (countEl) countEl.textContent = `${total} ${total === 1 ? "note" : "notes"}`;
          document.querySelectorAll('[data-count-key="guestbook"]').forEach((el) => {
            el.textContent = String(total);
          });
          form.reset();
          if (statusEl) {
            statusEl.textContent = "Signed! Saved to Sahil's guestbook.";
            statusEl.classList.remove("is-error");
            statusEl.hidden = false;
          }
          sendCardReaction(
            `just signed your guestbook as ${nameVal}`,
            `[CARD INTERACTION — GUESTBOOK SIGNED]\nVisitor '${nameVal}'${handleVal ? ` (${handleVal})` : ""} just signed your guestbook with vibe '${activeVibe}' and left the note: "${msgVal.slice(0, 180)}". Thank them warmly and react naturally in 1-2 short casual bubbles to their name and note.`
          );
        } catch (err) {
          if (statusEl) {
            statusEl.textContent = err.message || "Error saving note.";
            statusEl.classList.add("is-error");
            statusEl.hidden = false;
          }
        } finally {
          if (submitBtn) {
            submitBtn.disabled = false;
            submitBtn.textContent = "Sign";
          }
        }
      });
    }

    if (cardType === "lora_diff") {
      const form = wrap.querySelector("[data-diff-form]");
      const input = form?.querySelector('input[name="prompt"]');
      const submitBtn = form?.querySelector("[data-diff-submit]");
      const baseEl = wrap.querySelector("[data-diff-base]");
      const loraEl = wrap.querySelector("[data-diff-lora]");
      const baseMeta = wrap.querySelector("[data-diff-base-meta]");
      const loraMeta = wrap.querySelector("[data-diff-lora-meta]");

      async function runCompare(promptVal) {
        const clean = (promptVal || "").trim();
        if (!clean) return;
        if (input) input.value = clean;
        if (submitBtn) {
          submitBtn.disabled = true;
          submitBtn.textContent = "Running...";
        }
        if (baseEl) baseEl.innerHTML = `<p class="diff-placeholder">Running Base Gemma 4...</p>`;
        if (loraEl) loraEl.innerHTML = `<p class="diff-placeholder">Running Sahil LoRA...</p>`;
        try {
          const res = await fetch("/api/compare-lora", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ prompt: clean, session_id: state.sessionId }),
          });
          const payload = await readJsonSafe(res);
          if (!res.ok) {
            throw new Error(
              payload.detail ||
                (res.status === 429 ? "Too many requests — try again shortly." : "Comparison failed")
            );
          }
          if (baseEl) baseEl.innerHTML = renderBubbleLinesHtml(payload.base_reply, "diff-dm-bubble is-base");
          if (loraEl) loraEl.innerHTML = renderBubbleLinesHtml(payload.lora_reply, "diff-dm-bubble is-lora");
          if (baseMeta) baseMeta.textContent = `${payload.base_ms}ms · OFF`;
          if (loraMeta) loraMeta.innerHTML = `<span class="pill-live-dot"></span>${esc(String(payload.lora_ms))}ms · ON`;
        } catch (err) {
          if (baseEl) baseEl.innerHTML = `<p class="diff-placeholder is-error">${esc(err.message)}</p>`;
          if (loraEl) loraEl.innerHTML = `<p class="diff-placeholder">—</p>`;
        } finally {
          if (submitBtn) {
            submitBtn.disabled = false;
            submitBtn.textContent = "Run Split";
          }
        }
      }

      form?.addEventListener("submit", (e) => {
        e.preventDefault();
        runCompare(input?.value || "");
      });

      wrap.querySelectorAll("[data-diff-preset]").forEach((btn) => {
        btn.addEventListener("click", () => {
          runCompare(btn.getAttribute("data-diff-preset") || "");
        });
      });

      if (data.initial_prompt) {
        runCompare(data.initial_prompt);
      }
    }

    if (cardType === "ping_sahil") {
      const form = wrap.querySelector("[data-ping-form]");
      const statusEl = wrap.querySelector("[data-ping-status]");
      const submitBtn = wrap.querySelector("[data-ping-submit]");
      let activeReason = data.default_reason || "hello";

      wrap.querySelectorAll("[data-ping-reasons] [data-reason]").forEach((pill) => {
        pill.addEventListener("click", () => {
          wrap.querySelectorAll("[data-ping-reasons] [data-reason]").forEach((p) => p.classList.remove("is-active"));
          pill.classList.add("is-active");
          activeReason = pill.getAttribute("data-reason") || "hello";
        });
      });

      form?.addEventListener("submit", async (e) => {
        e.preventDefault();
        const nameVal = (form.querySelector('input[name="name"]')?.value || "").trim();
        const contactVal = (form.querySelector('input[name="contact"]')?.value || "").trim();
        const msgVal = (form.querySelector('textarea[name="message"]')?.value || "").trim();
        const includeSummary = Boolean(form.querySelector('input[name="include_summary"]')?.checked);
        if (!nameVal || !contactVal || !msgVal) return;

        if (submitBtn) {
          submitBtn.disabled = true;
          submitBtn.textContent = "Sending...";
        }
        try {
          const res = await fetch("/api/ping-sahil", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
              name: nameVal,
              contact: contactVal,
              reason: activeReason,
              message: msgVal,
              include_chat_summary: includeSummary,
              history: includeSummary ? state.history.slice(-6) : [],
            }),
          });
          const payload = await readJsonSafe(res);
          if (!res.ok) {
            throw new Error(
              payload.detail ||
                (res.status === 429 ? "Too many requests — try again shortly." : "Could not send ping")
            );
          }
          const channels = (payload.delivered_via || ["sqlite"]).filter((c) => c !== "sqlite");
          const viaStr = channels.length ? `Sent live via ${channels.join(" + ")} & logged!` : "Ping saved to Sahil's inbox!";
          form.reset();
          if (statusEl) {
            statusEl.textContent = viaStr;
            statusEl.classList.remove("is-error");
            statusEl.hidden = false;
          }
          sendCardReaction(
            `just sent a ping to real you`,
            `[CARD INTERACTION — PING SENT TO REAL SAHIL]\nVisitor '${nameVal}' just sent a direct ping to real Sahil (reason: ${activeReason}) saying: "${msgVal.slice(0, 160)}". Briefly acknowledge in 1-2 casual bubbles that it got forwarded straight to real you.`
          );
        } catch (err) {
          if (statusEl) {
            statusEl.textContent = err.message || "Error sending ping.";
            statusEl.classList.add("is-error");
            statusEl.hidden = false;
          }
        } finally {
          if (submitBtn) {
            submitBtn.disabled = false;
            submitBtn.textContent = "Send Ping";
          }
        }
      });
    }

    if (cardType === "turing_test") {
      const stageEl = wrap.querySelector("[data-turing-stage]");
      const scoreBadge = wrap.querySelector("[data-turing-score]");
      const totalRounds = Number(data.rounds_per_game || 3);
      let currentRound = 0;
      let correctCount = 0;
      let seenIds = [];

      async function loadNextRound() {
        currentRound += 1;
        if (scoreBadge) {
          scoreBadge.textContent = `Round ${currentRound}/${totalRounds} · ${correctCount}/${currentRound - 1} right`;
        }
        if (stageEl) {
          stageEl.innerHTML = `<p class="turing-loading">Generating live LoRA clone reply for Round ${currentRound}...</p>`;
        }
        try {
          const res = await fetch("/api/turing/round", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ seen_ids: seenIds, session_id: state.sessionId }),
          });
          const round = await readJsonSafe(res);
          if (!res.ok) {
            throw new Error(
              round.detail ||
                (res.status === 429 ? "Too many requests — try again shortly." : "Could not load round")
            );
          }
          if (round.round_id) seenIds.push(round.round_id);

          const turns = round.context_turns || [{ role: "user", bubbles: round.prompt_bubbles || [] }];
          const threadHtml = turns
            .map((t) => {
              const isSahil = t.role === "assistant";
              const bClass = isSahil ? "turing-sahil-bubble" : "turing-prompt-bubble";
              const rowClass = isSahil ? "turing-turn-row is-sahil" : "turing-turn-row is-them";
              const inner = (t.bubbles || []).map((b) => `<div class="${bClass}">${esc(b)}</div>`).join("");
              return `<div class="${rowClass}"><span class="turing-who">${isSahil ? "SAHIL" : "THEM"}</span><div class="turing-turn-bubbles">${inner}</div></div>`;
            })
            .join("");

          if (stageEl) {
            stageEl.innerHTML = `
              <div class="turing-prompt-block">
                <span class="turing-kicker">REAL DM CONTEXT <span class="pill">${esc(round.tag || "DM")}</span></span>
                <div class="turing-thread">${threadHtml}</div>
              </div>
              <p class="turing-question">Which next reply is the <strong>REAL Sahil</strong>?</p>
              <div class="turing-options">
                <button type="button" class="turing-opt" data-turing-pick="a">
                  <span class="turing-opt-label">Option A</span>
                  <div class="turing-opt-bubbles">${renderBubbleLinesHtml(round.option_a, "diff-dm-bubble is-lora")}</div>
                </button>
                <button type="button" class="turing-opt" data-turing-pick="b">
                  <span class="turing-opt-label">Option B</span>
                  <div class="turing-opt-bubbles">${renderBubbleLinesHtml(round.option_b, "diff-dm-bubble is-lora")}</div>
                </button>
              </div>
              <div class="turing-reveal" data-turing-reveal hidden></div>
            `;

            const opts = stageEl.querySelectorAll("[data-turing-pick]");
            const revealEl = stageEl.querySelector("[data-turing-reveal]");
            opts.forEach((btn) => {
              btn.addEventListener("click", () => {
                const pick = btn.getAttribute("data-turing-pick");
                const isCorrect = pick === round.real_choice;
                if (isCorrect) correctCount += 1;

                opts.forEach((o) => {
                  o.disabled = true;
                  const side = o.getAttribute("data-turing-pick");
                  const isReal = side === round.real_choice;
                  o.classList.add(isReal ? "is-real" : "is-clone");
                  const lbl = o.querySelector(".turing-opt-label");
                  if (lbl) lbl.textContent = isReal ? `Option ${side.toUpperCase()} · REAL SAHIL` : `Option ${side.toUpperCase()} · AI CLONE`;
                });

                if (scoreBadge) {
                  scoreBadge.textContent = `Round ${currentRound}/${totalRounds} · ${correctCount}/${currentRound} right`;
                }

                const isLast = currentRound >= totalRounds;
                const fooled = totalRounds - correctCount;
                const verdictText = isCorrect
                  ? "Spot on — you caught the real Sahil!"
                  : "Fooled! That one was generated live by Sahil's LoRA.";
                const finalSummary = isLast
                  ? `<p class="turing-final">Final score: <strong>${correctCount}/${totalRounds}</strong> (${fooled === 0 ? "You know Sahil too well!" : `The clone fooled you ${fooled}/${totalRounds} time${fooled === 1 ? "" : "s"}!`})</p>`
                  : "";

                if (revealEl) {
                  revealEl.innerHTML = `
                    <p class="turing-verdict ${isCorrect ? "is-win" : "is-fooled"}">${verdictText}</p>
                    ${finalSummary}
                    <button type="button" class="gen-btn-primary" data-turing-next>
                      ${isLast ? "Play Again" : "Next Round &rarr;"}
                    </button>
                  `;
                  revealEl.hidden = false;
                  revealEl.querySelector("[data-turing-next]")?.addEventListener("click", () => {
                    if (isLast) {
                      currentRound = 0;
                      correctCount = 0;
                      if (seenIds.length >= (round.total_pool || 12) - 2) seenIds = [];
                    }
                    loadNextRound();
                  });
                }

                if (isLast) {
                  sendCardReaction(
                    `just finished your turing test (${correctCount}/${totalRounds})`,
                    `[CARD INTERACTION — TURING TEST FINISHED]\nThe visitor just finished all ${totalRounds} rounds of your Mini Turing Test! They spotted the real Sahil ${correctCount}/${totalRounds} times (your AI clone fooled them ${fooled}/${totalRounds} times). React playfully in 1-2 short casual bubbles — roast them a bit if your clone fooled them, or give props if they spotted you every time!`
                  );
                }
              });
            });
          }
        } catch (err) {
          if (stageEl) stageEl.innerHTML = `<p class="turing-loading is-error">${esc(err.message)}</p>`;
        }
      }

      loadNextRound();
    }
  }

  // -------------------------------------------------------------------------
  // Interactive Lightbox Gallery (Prev/Next + Keyboard + Circle Crop)
  // -------------------------------------------------------------------------
  function openLightboxGallery(photos, startIndex) {
    state.lightboxPhotos = photos || [];
    if (!state.lightboxPhotos.length) return;
    state.lightboxIndex = Math.max(0, Math.min(startIndex, state.lightboxPhotos.length - 1));
    renderLightboxSlide();
    dom.lightbox.hidden = false;
  }

  function stopLightboxVideo() {
    if (!dom.lightboxVideo) return;
    dom.lightboxVideo.pause();
    dom.lightboxVideo.removeAttribute("src");
    dom.lightboxVideo.load();
    dom.lightboxVideo.hidden = true;
  }

  function renderLightboxSlide() {
    const photos = state.lightboxPhotos;
    const photo = photos[state.lightboxIndex];
    if (!photo) return;

    const isVideo = isVideoMedia(photo);
    const isCircle = !isVideo && photo.preferred_shape === "circle";
    state.lightboxCircleMode = isCircle;

    if (isVideo && dom.lightboxVideo) {
      dom.lightboxImg.hidden = true;
      dom.lightboxImg.src = "";
      dom.lightboxVideo.hidden = false;
      dom.lightboxVideo.src = photo.url;
      dom.lightboxVideo.currentTime = 0;
      dom.lightboxVideo.play().catch(() => {});
    } else {
      stopLightboxVideo();
      dom.lightboxImg.hidden = false;
      dom.lightboxImg.src = photo.url;
      dom.lightboxImg.alt = photo.caption || "Photo";
    }

    dom.lightboxCaption.textContent = photo.caption || "";
    dom.lightboxStory.textContent = photo.story || "";
    dom.lightboxCategory.textContent = isVideo
      ? "VIDEO"
      : (photo.category || "PHOTO").toUpperCase();
    dom.lightboxCounter.textContent = `${state.lightboxIndex + 1} / ${photos.length}`;

    dom.lightboxTags.innerHTML = (photo.tags || [])
      .map((t) => `<span class="pill">#${esc(t)}</span>`)
      .join("");

    const showNav = photos.length > 1;
    dom.lightboxPrev.hidden = !showNav;
    dom.lightboxNext.hidden = !showNav;
    dom.lightboxShapeToggle.hidden = !isCircle;
    applyLightboxShape();
  }

  function stepLightbox(delta) {
    if (state.lightboxPhotos.length <= 1) return;
    const len = state.lightboxPhotos.length;
    state.lightboxIndex = (state.lightboxIndex + delta + len) % len;
    renderLightboxSlide();
  }

  function applyLightboxShape() {
    if (state.lightboxCircleMode) {
      dom.lightboxImg.classList.add("is-circle");
      dom.lightboxShapeToggle.textContent = "View full frame";
    } else {
      dom.lightboxImg.classList.remove("is-circle");
      dom.lightboxShapeToggle.textContent = "Circle crop preview";
    }
  }

  function closeLightbox() {
    stopLightboxVideo();
    dom.lightbox.hidden = true;
    state.lightboxPhotos = [];
  }

  dom.lightboxBackdrop.addEventListener("click", closeLightbox);
  dom.lightboxClose.addEventListener("click", closeLightbox);
  dom.lightboxPrev.addEventListener("click", () => stepLightbox(-1));
  dom.lightboxNext.addEventListener("click", () => stepLightbox(1));
  dom.lightboxShapeToggle.addEventListener("click", () => {
    state.lightboxCircleMode = !state.lightboxCircleMode;
    applyLightboxShape();
  });
  document.addEventListener("keydown", (e) => {
    if (dom.lightbox.hidden) return;
    if (e.key === "Escape") closeLightbox();
    else if (e.key === "ArrowLeft") stepLightbox(-1);
    else if (e.key === "ArrowRight") stepLightbox(1);
  });

  // -------------------------------------------------------------------------
  // Clean Avatar-less DM Rendering Helpers
  // -------------------------------------------------------------------------
  function appendVisitorBurst(bubbles, turnId) {
    const group = document.createElement("div");
    group.className = "turn-group visitor";
    group.dataset.turnId = String(turnId);

    const bubbleWraps = [];
    bubbles.forEach((text, i) => {
      const wrap = document.createElement("div");
      wrap.className = "visitor-bubble-wrap";
      wrap.dataset.bubbleIndex = String(i + 1);

      const b = document.createElement("div");
      b.className = "bubble bubble-visitor";
      b.textContent = text;

      const reactStack = document.createElement("div");
      reactStack.className = "reaction-stack";

      wrap.appendChild(b);
      wrap.appendChild(reactStack);
      group.appendChild(wrap);
      bubbleWraps.push(wrap);
    });

    dom.chatStream.appendChild(group);
    scrollToBottom(true);
    return bubbleWraps;
  }

  function attachReactionToBubble(bubbleWraps, bubbleIndex, emoji) {
    if (!bubbleWraps.length) return;
    const clampedIdx = Math.min(Math.max(1, Number(bubbleIndex) || 1), bubbleWraps.length) - 1;
    const targetWrap = bubbleWraps[clampedIdx];
    const stack = targetWrap.querySelector(".reaction-stack");
    if (!stack) return;

    targetWrap.classList.add("has-reaction");
    const badge = document.createElement("span");
    badge.className = "reaction-badge";
    badge.textContent = emoji;
    badge.title = `Sahil reacted ${emoji} to message [${clampedIdx + 1}]`;
    stack.appendChild(badge);
    scrollToBottom();
  }

  function createTypingIndicator(initialStatus = "Reading...") {
    const row = document.createElement("div");
    row.className = "typing-row";
    row.innerHTML = `
      <div class="typing-bubble">
        <span class="typing-dots" aria-hidden="true"><span></span><span></span><span></span></span>
        <span class="status-text">${esc(initialStatus)}</span>
      </div>
    `;
    dom.chatStream.appendChild(row);
    scrollToBottom(true);
    return {
      el: row,
      setStatus(text) {
        const st = row.querySelector(".status-text");
        if (st) st.textContent = text;
      },
      moveToBottom() {
        dom.chatStream.appendChild(row);
        scrollToBottom();
      },
      remove() {
        row.remove();
      },
    };
  }

  function createSahilTurnGroup() {
    const group = document.createElement("div");
    group.className = "turn-group sahil";
    dom.chatStream.appendChild(group);
    return {
      el: group,
      appendBubble(text) {
        const wrap = document.createElement("div");
        wrap.className = "sahil-bubble-wrap";

        const b = document.createElement("div");
        b.className = "bubble bubble-sahil";
        b.textContent = text;

        wrap.appendChild(b);
        group.appendChild(wrap);
        scrollToBottom();
      },
    };
  }

  function showInlineError(message, retryCallback = null, isColdStart = false) {
    const banner = document.createElement("div");
    banner.className = isColdStart ? "error-banner is-cold-start" : "error-banner";
    banner.innerHTML = `<span>${esc(message)}</span>`;
    if (typeof retryCallback === "function") {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "btn-retry-inline";
      btn.textContent = "Retry";
      btn.addEventListener("click", () => {
        banner.remove();
        retryCallback();
      });
      banner.appendChild(btn);
    }
    dom.chatStream.appendChild(banner);
    scrollToBottom(true);
  }

  // -------------------------------------------------------------------------
  // SSE Stream Consumption & Turn Orchestration (Synced to Pixel Sahil)
  // -------------------------------------------------------------------------
  function sendCardReaction(promptText, eventContext) {
    if (!promptText || !eventContext || state.isStreaming) return;
    sendTurn([promptText], null, null, {
      silentUser: true,
      skipRouter: true,
      cardEventContext: eventContext,
    });
  }

  async function sendTurn(rawBubbles, premadeTool = null, premadeArgs = null, opts = {}) {
    const bubbles = rawBubbles.map((b) => b.trim()).filter(Boolean);
    if (!bubbles.length || state.isStreaming) return;

    const silentUser = Boolean(opts.silentUser);
    const skipRouter = Boolean(opts.skipRouter);
    const skipVoice = Boolean(opts.skipVoice);
    const cardEventContext = opts.cardEventContext || null;

    state.isStreaming = true;
    updateSendButtonState();

    if (!dom.welcomeView.hidden) {
      dom.welcomeView.hidden = true;
      if (dom.quickRailWrap) {
        dom.quickRailWrap.hidden = false;
        requestAnimationFrame(updateQuickRailNav);
      }
    }

    const avatarCtrl = window.PixelSahil;
    if (avatarCtrl) avatarCtrl.setMode(skipRouter ? "speaking" : "tools");

    const turnId = ++state.turnCounter;
    const visitorWraps = silentUser ? [] : appendVisitorBurst(bubbles, turnId);
    const initialTypingLabel =
      !state.gpuWarm && !skipVoice
        ? "Waking up GPU (~1–2 min on cold start)..."
        : skipRouter
        ? "Typing..."
        : premadeTool
        ? "Loading card..."
        : "Reading...";
    const typing = createTypingIndicator(initialTypingLabel);

    let receivedFirstToken = false;
    const slowWaitTimer = !skipVoice
      ? setTimeout(() => {
          if (!receivedFirstToken && state.appMode === "vllm") {
            typing.setStatus("GPU cold-starting (~1–2 min, hang tight)...");
            startColdStartPolling();
          }
        }, 5500)
      : null;

    let sahilGroup = null;
    const bubbleQueue = [];
    let queueDraining = false;
    let streamFinished = false;
    let resolveDrain = null;
    const drainComplete = new Promise((res) => {
      resolveDrain = res;
    });

    async function drainBubbleQueue() {
      if (queueDraining) return;
      queueDraining = true;

      while (bubbleQueue.length > 0) {
        const nextText = bubbleQueue.shift();
        typing.setStatus("Typing...");
        typing.moveToBottom();
        await sleep(320);

        if (!sahilGroup) {
          sahilGroup = createSahilTurnGroup();
        }
        sahilGroup.appendBubble(nextText);
        if (avatarCtrl) avatarCtrl.pulseBubble();
        if (bubbleQueue.length > 0 || !streamFinished) {
          typing.moveToBottom();
        }
      }

      queueDraining = false;
      if (streamFinished && bubbleQueue.length === 0) {
        resolveDrain();
      }
    }

    state.abortController = new AbortController();

    try {
      const response = await fetch("/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        signal: state.abortController.signal,
        body: JSON.stringify({
          bubbles,
          history: state.history,
          premade_tool: premadeTool,
          premade_args: premadeArgs,
          shown_cards: Array.from(state.shownCards),
          skip_router: skipRouter,
          skip_voice: skipVoice,
          card_event_context: cardEventContext,
          session_id: state.sessionId,
        }),
      });

      if (!response.ok || !response.body) {
        const errBody = await readJsonSafe(response);
        const httpErr = new Error(
          errBody.detail ||
            (response.status === 429
              ? "Whoa slow down — too many messages right now. Try again in a bit."
              : `Server returned HTTP ${response.status}`)
        );
        httpErr.status = response.status;
        throw httpErr;
      }

      const reader = response.body.getReader();
      const decoder = new TextDecoder("utf-8");
      let buffer = "";

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });

        buffer = buffer.replace(/\r\n/g, "\n");
        let sepIndex;
        while ((sepIndex = buffer.indexOf("\n\n")) !== -1) {
          const rawEvent = buffer.slice(0, sepIndex).trim();
          buffer = buffer.slice(sepIndex + 2);
          if (!rawEvent) continue;

          let eventName = "message";
          const dataLines = [];
          for (const line of rawEvent.split("\n")) {
            if (line.startsWith("event:")) {
              eventName = line.slice(6).trim();
            } else if (line.startsWith("data:")) {
              dataLines.push(line.slice(5).trim());
            }
          }
          if (!dataLines.length) continue;

          let payload;
          try {
            payload = JSON.parse(dataLines.join("\n"));
          } catch {
            continue;
          }

          if (eventName === "status") {
            const stText = payload.text || "Typing...";
            typing.setStatus(stText);
            if (avatarCtrl) {
              avatarCtrl.setMode(/pulling|loading|reading|grabbing|running/i.test(stText) ? "tools" : "speaking");
            }
          } else if (eventName === "tool_card") {
            if (avatarCtrl) avatarCtrl.setMode("tools");
            if (payload.card_key) {
              state.shownCards.add(payload.card_key);
            }
            const activeKb = mapCardToKbId(payload.card_type, payload.data);
            if (activeKb) setActiveSidebarItem(activeKb);
            const cardEl = renderToolCard(payload.card_type, payload.data);
            if (cardEl) {
              dom.chatStream.insertBefore(cardEl, typing.el);
              scrollToBottom(true);
            }
          } else if (eventName === "token") {
            receivedFirstToken = true;
            if (!state.gpuWarm) markGpuWarm(false);
            if (avatarCtrl && payload.text) {
              avatarCtrl.onToken(payload.text);
            }
          } else if (eventName === "reaction") {
            attachReactionToBubble(visitorWraps, payload.bubble_index, payload.emoji);
          } else if (eventName === "bubble") {
            if (payload.text) {
              bubbleQueue.push(payload.text);
              drainBubbleQueue();
            }
          } else if (eventName === "done") {
            if (!payload.skipped_voice) {
              const userContent =
                payload.user_turn_content || bubbles.map((b, i) => `[${i + 1}] ${b}`).join("\n");
              state.history.push({ role: "user", content: userContent });
              if (payload.raw_reply) {
                state.history.push({ role: "assistant", content: payload.raw_reply });
              }
            }
          } else if (eventName === "error") {
            showInlineError(payload.message || "Something went wrong generating a reply.");
          }
        }
      }
    } catch (err) {
      if (err.name !== "AbortError") {
        const msg = String(err.message || "");
        if (err.status === 429) {
          showInlineError(msg);
        } else {
          const looksCold =
            state.appMode === "vllm" &&
            (!state.gpuWarm || /504|502|503|timeout|failed to fetch|network/i.test(msg));
          if (looksCold) {
            startColdStartPolling();
            showInlineError(
              "Sahil's GPU is still cold-starting (~1–2 min on first boot). Hang tight until the banner clears, then hit Retry!",
              () => sendTurn(bubbles, premadeTool, premadeArgs, opts),
              true
            );
          } else {
            showInlineError(`Connection issue: ${msg}`);
          }
        }
      }
    } finally {
      if (slowWaitTimer) clearTimeout(slowWaitTimer);
      streamFinished = true;
      if (!queueDraining && bubbleQueue.length === 0) {
        resolveDrain();
      }
      await drainComplete;
      typing.remove();
      if (avatarCtrl) avatarCtrl.setMode("idle");
      state.isStreaming = false;
      state.abortController = null;
      updateSendButtonState();
      dom.chatInput.focus();
    }
  }

  // -------------------------------------------------------------------------
  // Composer Input & Reset Handlers
  // -------------------------------------------------------------------------
  function autoResizeInput() {
    dom.chatInput.style.height = "auto";
    dom.chatInput.style.height = `${Math.min(dom.chatInput.scrollHeight, 140)}px`;

    const lines = dom.chatInput.value
      .split("\n")
      .map((l) => l.trim())
      .filter(Boolean);
    if (lines.length > 1) {
      dom.burstCounter.textContent = `${lines.length} bubbles queued`;
      dom.burstCounter.hidden = false;
    } else {
      dom.burstCounter.hidden = true;
    }
    updateSendButtonState();
  }

  function updateSendButtonState() {
    const hasText = dom.chatInput.value.trim().length > 0;
    dom.btnSend.disabled = state.isStreaming || !hasText;
  }

  let warmupSent = false;
  let coldPollTimer = null;
  let coldClockTimer = null;
  let coldStartedAt = 0;

  function formatElapsed(ms) {
    const secs = Math.max(0, Math.floor(ms / 1000));
    const m = Math.floor(secs / 60);
    const s = String(secs % 60).padStart(2, "0");
    return `${m}:${s}`;
  }

  function markGpuWarm(showReadyToast = true) {
    const wasCold = !state.gpuWarm;
    state.gpuWarm = true;
    if (coldPollTimer) {
      clearInterval(coldPollTimer);
      coldPollTimer = null;
    }
    if (coldClockTimer) {
      clearInterval(coldClockTimer);
      coldClockTimer = null;
    }
    if (dom.coldStartBanner) dom.coldStartBanner.hidden = true;
    if (wasCold && showReadyToast) {
      showToast("GPU is warm — Sahil's clone is ready!");
    }
  }

  async function pollWarmupOnce() {
    try {
      const res = await fetch("/api/warmup", { method: "POST" });
      if (!res.ok) return;
      const data = await res.json();
      if (data.mode) state.appMode = data.mode;
      if (data.warm) {
        markGpuWarm(true);
      } else if (data.mode === "vllm") {
        startColdStartPolling();
      }
    } catch {
      // Ignore transient network hiccups during polling
    }
  }

  function startColdStartPolling() {
    if (state.gpuWarm) {
      state.gpuWarm = false;
      coldStartedAt = Date.now();
    }
    if (!coldStartedAt) coldStartedAt = Date.now();
    if (dom.coldStartBanner) dom.coldStartBanner.hidden = false;
    if (dom.coldStartTimer) dom.coldStartTimer.textContent = formatElapsed(Date.now() - coldStartedAt);

    if (!coldClockTimer) {
      coldClockTimer = setInterval(() => {
        const elapsed = Date.now() - coldStartedAt;
        if (dom.coldStartTimer) dom.coldStartTimer.textContent = formatElapsed(elapsed);
        // Stop polling after 4 minutes to avoid endless background requests
        if (elapsed > 240_000) {
          markGpuWarm(false);
        }
      }, 1000);
    }
    if (!coldPollTimer) {
      coldPollTimer = setInterval(pollWarmupOnce, 7000);
    }
  }

  function triggerModalWarmup() {
    if (warmupSent) return;
    if (navigator.webdriver || document.visibilityState === "hidden") return;
    warmupSent = true;
    pollWarmupOnce();
  }

  // Wake Modal GPU as soon as a real human visitor opens the site (link-preview bots never run JS!)
  setTimeout(triggerModalWarmup, 400);
  dom.chatInput.addEventListener("focus", triggerModalWarmup);

  dom.chatInput.addEventListener("input", autoResizeInput);

  dom.chatInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      submitComposer();
    }
  });

  dom.chatForm.addEventListener("submit", (e) => {
    e.preventDefault();
    submitComposer();
  });

  function submitComposer() {
    if (state.isStreaming) return;
    const raw = dom.chatInput.value;
    const bubbles = raw
      .split("\n")
      .map((l) => l.trim())
      .filter(Boolean);
    if (!bubbles.length) return;

    dom.chatInput.value = "";
    autoResizeInput();
    sendTurn(bubbles);
  }

  function resetChat() {
    if (state.abortController) {
      state.abortController.abort();
    }
    if (window.PixelSahil) window.PixelSahil.reset();
    setActiveSidebarItem(null);
    closeMobileSidebar();
    state.sessionId = createSessionId();
    state.history = [];
    state.shownCards = new Set();
    state.isStreaming = false;
    state.turnCounter = 0;
    dom.chatStream.innerHTML = "";
    dom.welcomeView.hidden = false;
    if (dom.quickRailWrap) dom.quickRailWrap.hidden = true;
    dom.chatInput.value = "";
    autoResizeInput();
    dom.chatScroll.scrollTo({ top: 0, behavior: "smooth" });
    dom.chatInput.focus();
  }

  dom.btnReset?.addEventListener("click", resetChat);
  dom.btnResetMobile?.addEventListener("click", resetChat);

  // -------------------------------------------------------------------------
  // Init
  // -------------------------------------------------------------------------
  if (window.PixelSahil) {
    window.PixelSahil.init();
  }
  loadConfig();
})();
