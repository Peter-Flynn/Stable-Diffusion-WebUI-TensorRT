(function () {
    const BANNER_ID = "trt_quant_banner";
    const TOOLTIP_ID = "trt_quant_tooltip";
    const THROTTLE_MS = 4000;

    let lastFetchAt = 0;
    let inFlight = false;
    let pendingTimer = null;
    let pendingRefresh = false;
    let pendingForce = false;
    let lastStateKey = "";

    const getRoot = () => (typeof gradioApp === "function" && gradioApp()) || document;
    const byId = (root, id) => (root.getElementById ? root.getElementById(id) : root.querySelector("#" + id));

    function el(tag, attrs, ...children) {
        const node = document.createElement(tag);
        for (const [k, v] of Object.entries(attrs)) {
            if (k === "id" || k === "className" || k === "textContent") node[k] = v;
            else node.setAttribute(k, v);
        }
        for (const child of children) node.appendChild(child);
        return node;
    }

    function ensureBanner() {
        const root = getRoot();
        let banner = byId(root, BANNER_ID);
        if (banner) return banner;
        const tabs = byId(root, "tabs");
        if (!tabs || !tabs.parentNode) return null;
        banner = el(
            "div",
            { id: BANNER_ID, role: "status", "aria-live": "polite" },
            el(
                "div",
                { className: "trt-quant-pill", tabindex: "0", "aria-describedby": TOOLTIP_ID },
                el("span", { className: "trt-quant-icon", "aria-hidden": "true", textContent: "\u26A0" }),
                el("span", { className: "trt-quant-title" }),
                el("span", { className: "trt-quant-hint", "aria-hidden": "true", textContent: "\u24D8" }),
                el("div", { id: TOOLTIP_ID, className: "trt-quant-tooltip", role: "tooltip" })
            )
        );
        tabs.parentNode.insertBefore(banner, tabs);
        return banner;
    }

    function applyBannerState(data) {
        const visible = Boolean(data && data.visible);
        const title = visible && typeof data.title === "string" ? data.title : "";
        const tooltip = visible && typeof data.tooltip === "string" ? data.tooltip : "";
        const key = JSON.stringify([visible, title, tooltip]);
        if (key === lastStateKey) return;
        const banner = ensureBanner();
        if (!banner) return;
        lastStateKey = key;
        const titleEl = banner.querySelector(".trt-quant-title");
        const tipEl = banner.querySelector(".trt-quant-tooltip");
        if (titleEl) titleEl.textContent = title;
        if (tipEl) tipEl.textContent = tooltip;
        banner.classList.toggle("trt-quant-visible", visible);
    }

    async function doFetch() {
        if (document.hidden) return;
        inFlight = true;
        lastFetchAt = Date.now();
        try {
            const resp = await fetch("./trt/quant-warning", { cache: "no-store" });
            const data = resp.ok ? await resp.json() : null;
            if (data && typeof data === "object") applyBannerState(data);
        } catch (_) {
            // Ignore transient errors during WebUI reload/shutdown.
        } finally {
            inFlight = false;
            if (pendingRefresh) {
                const forceNext = pendingForce;
                pendingRefresh = pendingForce = false;
                scheduleRefresh(forceNext);
            }
        }
    }

    function scheduleRefresh(force) {
        if (document.hidden) return;
        if (inFlight) {
            pendingRefresh = true;
            if (force) pendingForce = true;
            return;
        }
        const elapsed = Date.now() - lastFetchAt;
        if (force || elapsed >= THROTTLE_MS) {
            if (pendingTimer !== null) {
                clearTimeout(pendingTimer);
                pendingTimer = null;
            }
            doFetch();
        } else if (pendingTimer === null) {
            pendingTimer = setTimeout(() => {
                pendingTimer = null;
                doFetch();
            }, THROTTLE_MS - elapsed);
        }
    }

    if (typeof onUiLoaded === "function") onUiLoaded(() => { ensureBanner(); scheduleRefresh(true); });
    if (typeof onUiTabChange === "function") {
        onUiTabChange(() => {
            const tab = typeof get_uiCurrentTabContent === "function" ? get_uiCurrentTabContent() : null;
            if (tab && tab.id === "tab_tensorrt") byId(getRoot(), "trt_refresh")?.click();
            scheduleRefresh(true);
        });
    }
    if (typeof onOptionsChanged === "function") onOptionsChanged(() => scheduleRefresh(true));
    if (typeof onAfterUiUpdate === "function") onAfterUiUpdate(() => scheduleRefresh(false));
    document.addEventListener("visibilitychange", () => { if (!document.hidden) scheduleRefresh(true); });
})();
