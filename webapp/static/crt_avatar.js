/**
 * Floating Pixel Sahil Talking Head Controller
 *
 * Preloads the 4 high-likeness 64x64 transparent-background pixel-art sprites
 * generated directly from `me_main.jfif`:
 *   - /static/pixel_sahil_closed.png (idle)
 *   - /static/pixel_sahil_half.png   (mid-jaw open)
 *   - /static/pixel_sahil_open.png   (wide-jaw open)
 *   - /static/pixel_sahil_blink.png  (idle blink)
 *
 * Drives smooth jaw-flap animation (`closed` -> `half` -> `open` -> `half` -> `closed`)
 * synced live to incoming SSE `event: token` chunks, plus natural idle blinking.
 */

(() => {
  "use strict";

  const SPRITES = {
    closed: "/static/pixel_sahil_closed.png",
    half: "/static/pixel_sahil_half.png",
    open: "/static/pixel_sahil_open.png",
    blink: "/static/pixel_sahil_blink.png?v=2",
  };

  const MODE_LABELS = {
    idle: "IDLE",
    tools: "FETCHING",
    speaking: "TALKING",
  };

  class PixelSahilController {
    constructor() {
      this.imgEls = [];
      this.containers = [];
      this.ledEls = [];
      this.labelEls = [];
      this.preloaded = {};

      this.mode = "idle"; // "idle" | "tools" | "speaking"
      this.mouthState = 0; // 0 = closed, 1 = half, 2 = open
      this.isBlinking = false;
      this.currentSpriteKey = "closed";

      this.mouthDecayTimer = null;
      this.blinkTimer = null;
      this.tokenStep = 0;
    }

    init() {
      // Preload all 4 sprites into browser memory for instant zero-flicker frame swaps
      Object.entries(SPRITES).forEach(([key, url]) => {
        const img = new Image();
        img.src = url;
        this.preloaded[key] = img;
      });

      this.imgEls = Array.from(document.querySelectorAll("[data-pixel-sahil-img]"));
      this.containers = Array.from(document.querySelectorAll("[data-pixel-sahil]"));
      this.ledEls = Array.from(document.querySelectorAll("[data-pixel-led]"));
      this.labelEls = Array.from(document.querySelectorAll("[data-pixel-label]"));

      this.setMode("idle");
      this.applyFrame();
      this.scheduleNextBlink();
    }

    setMode(newMode) {
      this.mode = newMode;
      const label = MODE_LABELS[newMode] || "IDLE";

      this.containers.forEach((el) => {
        el.dataset.state = newMode;
      });
      this.ledEls.forEach((el) => {
        el.dataset.state = newMode;
      });
      this.labelEls.forEach((el) => {
        el.textContent = label;
      });

      if (newMode !== "speaking") {
        clearTimeout(this.mouthDecayTimer);
        this.mouthState = 0;
      }
      this.applyFrame();
    }

    /**
     * Driven directly by live SSE `event: token` arrivals!
     * Cycles closed -> half -> open -> half -> closed smoothly with token rhythm.
     */
    onToken(chunk) {
      if (!chunk || typeof chunk !== "string") return;
      if (/^\[react/i.test(chunk.trim())) return;

      if (this.mode !== "speaking") {
        this.setMode("speaking");
      }

      const trimmed = chunk.trim();
      let nextMouth = 0;

      if (!trimmed) {
        nextMouth = chunk.includes("\n") ? 0 : 1;
      } else {
        this.tokenStep += 1;
        const isPunct = /^[.,!?;:\-–—]+$/.test(trimmed);
        const hasVowel = /[aeiouAEIOU]/.test(trimmed);
        if (isPunct) {
          nextMouth = 0;
        } else if (hasVowel && this.tokenStep % 2 === 1) {
          nextMouth = 2;
        } else {
          nextMouth = this.tokenStep % 3 === 0 ? 2 : 1;
        }
      }

      this.isBlinking = false;
      this.mouthState = nextMouth;
      this.applyFrame();

      clearTimeout(this.mouthDecayTimer);
      this.mouthDecayTimer = setTimeout(() => {
        if (this.mouthState === 2) {
          this.mouthState = 1;
          this.applyFrame();
          this.mouthDecayTimer = setTimeout(() => {
            this.mouthState = 0;
            this.applyFrame();
          }, 70);
        } else {
          this.mouthState = 0;
          this.applyFrame();
        }
      }, 135);
    }

    pulseBubble() {
      if (this.mode !== "speaking") return;
      this.mouthState = 1;
      this.applyFrame();
      clearTimeout(this.mouthDecayTimer);
      this.mouthDecayTimer = setTimeout(() => {
        this.mouthState = 0;
        this.applyFrame();
      }, 105);
    }

    reset() {
      clearTimeout(this.mouthDecayTimer);
      this.mouthState = 0;
      this.isBlinking = false;
      this.tokenStep = 0;
      this.setMode("idle");
      this.applyFrame();
    }

    scheduleNextBlink() {
      clearTimeout(this.blinkTimer);
      const delay = 2800 + Math.random() * 2700;
      this.blinkTimer = setTimeout(() => {
        // Blink naturally whenever idle or waiting (avoid interrupting wide speech)
        if (this.mouthState === 0) {
          this.isBlinking = true;
          this.applyFrame();
          setTimeout(() => {
            this.isBlinking = false;
            this.applyFrame();
            this.scheduleNextBlink();
          }, 140);
        } else {
          this.scheduleNextBlink();
        }
      }, delay);
    }

    applyFrame() {
      let key = "closed";
      if (this.mouthState === 2) {
        key = "open";
      } else if (this.mouthState === 1) {
        key = "half";
      } else if (this.isBlinking) {
        key = "blink";
      }

      if (key === this.currentSpriteKey && this.imgEls.every((img) => img.getAttribute("src"))) {
        return;
      }
      this.currentSpriteKey = key;
      const targetSrc = SPRITES[key];
      this.imgEls.forEach((img) => {
        img.src = targetSrc;
      });
    }
  }

  window.PixelSahil = new PixelSahilController();
})();
