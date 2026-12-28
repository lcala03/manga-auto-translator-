(() => {
  const INIT_DATA = window.__NAZUNA_EDITOR_INIT__ || {};

  const stage = document.getElementById("stage");
  const bgImg = document.getElementById("bgImg");
  const brushCanvas = document.getElementById("brushCanvas");
  const drawPreview = document.getElementById("drawPreview");
  const brushCursor = document.getElementById("brushCursor");

  const btnUndo = document.getElementById("btnUndo");
  const btnRedo = document.getElementById("btnRedo");
  const btnAdd = document.getElementById("btnAdd");
  const btnDelete = document.getElementById("btnDelete");
  const btnFontDown = document.getElementById("btnFontDown");
  const btnFontUp = document.getElementById("btnFontUp");
  const fontSlider = document.getElementById("fontSlider");
  const fontVal = document.getElementById("fontVal");
  const colorPicker = document.getElementById("colorPicker");
  const styleSelect = document.getElementById("styleSelect");
  const fontSelect = document.getElementById("fontSelect");
  const angleSlider = document.getElementById("angleSlider");
  const angleVal = document.getElementById("angleVal");
  const btnToggleVertical = document.getElementById("btnToggleVertical");
  const btnAiReplace = document.getElementById("btnAiReplace");
  const btnAiRestore = document.getElementById("btnAiRestore");
  const btnApply = document.getElementById("btnApply");

  const btnBrushMode = document.getElementById("btnBrushMode");
  const brushModeSelect = document.getElementById("brushModeSelect");
  const brushSizeSlider = document.getElementById("brushSizeSlider");
  const brushSizeVal = document.getElementById("brushSizeVal");
  const brushColorPicker = document.getElementById("brushColorPicker");
  const btnEyedropper = document.getElementById("btnEyedropper");
  const btnBrushApplyLama = document.getElementById("btnBrushApplyLama");
  const btnBrushClearMask = document.getElementById("btnBrushClearMask");
  const modeStatus = document.getElementById("modeStatus");
  const hintBar = document.getElementById("hintBar");
  const toast = document.getElementById("toast");

  const imgW = INIT_DATA.img_w || 1000;
  const imgH = INIT_DATA.img_h || 1400;
  const targetMode = INIT_DATA.mode || "batch"; // "batch" or "single"
  const sessionId = INIT_DATA.session_id || "";
  const pageIndex = Number(INIT_DATA.page_index ?? 0);
  const availableFonts = INIT_DATA.fonts || [];
  const styleFontsMap = INIT_DATA.style_fonts || {};
  const fontFamilyByPath = {};

  for (const f of availableFonts) {
    fontFamilyByPath[f.path] = f.family;
    const opt = document.createElement("option");
    opt.value = f.path;
    opt.textContent = f.name;
    fontSelect.appendChild(opt);
  }

  // 브러시 오버레이 캔버스 및 실제 마스크 캔버스(원본 해상도 1:1)
  brushCanvas.width = imgW;
  brushCanvas.height = imgH;
  const brushCtx = brushCanvas.getContext("2d");

  const maskCanvas = document.createElement("canvas");
  maskCanvas.width = imgW;
  maskCanvas.height = imgH;
  const maskCtx = maskCanvas.getContext("2d");

  function clearMaskCanvas() {
    maskCtx.fillStyle = "#000000";
    maskCtx.fillRect(0, 0, imgW, imgH);
    brushCtx.clearRect(0, 0, imgW, imgH);
    hasPendingMask = false;
    syncBrushControls();
  }

  function getApiBase() {
    try {
      if (
        window.parent &&
        window.parent.location &&
        window.parent.location.origin &&
        window.parent.location.origin !== "null"
      ) {
        return window.parent.location.origin;
      }
    } catch (_) {}
    if (window.location && window.location.origin && window.location.origin !== "null") {
      return window.location.origin;
    }
    return "";
  }

  function triggerParentRefresh() {
    window.parent.postMessage({ type: "MANGA_EDITOR_SAVED", mode: targetMode }, "*");
    try {
      const btnId = targetMode === "batch" ? "#btn_refresh_batch_editor" : "#btn_refresh_single_editor";
      const parentBtn = window.parent.document.querySelector(btnId);
      if (parentBtn) {
        const realBtn = parentBtn.tagName === "BUTTON" ? parentBtn : parentBtn.querySelector("button");
        if (realBtn) realBtn.click();
      }
    } catch (_) {}
  }

  let blocks = (INIT_DATA.blocks || []).map((b, i) => {
    const ts = b.typeset_box && b.typeset_box.length === 4 ? b.typeset_box : b.bbox;
    const st = String(b.style || "dialogue");
    const fp = b.font_path || styleFontsMap[st] || (availableFonts[0] ? availableFonts[0].path : "");
    return {
      id: Number(b.id || i + 1),
      original: String(b.original || ""),
      translated: String(b.translated || ""),
      bbox: b.bbox ? [...b.bbox] : [...ts],
      x1: Number(ts[0]),
      y1: Number(ts[1]),
      x2: Number(ts[2]),
      y2: Number(ts[3]),
      font_size: Number(b.font_size || b.rendered_font_size || 24),
      label: String(b.label || "text_bubble"),
      style: st,
      font_path: fp,
      angle: Number(b.angle || 0),
      vertical: Boolean(b.vertical || false),
      ai_replaced: Boolean(b.ai_replaced || false),
      dark: Boolean(b.dark || false),
      text_color: String(b.text_color || (b.dark ? "#FFFFFF" : "#000000")),
      stroke_color: b.stroke_color ? String(b.stroke_color) : null,
      stroke_width: Number(b.stroke_width ?? 0),
    };
  });

  let selectedId = null;
  let editingId = null;
  let scale = 1.0;
  let currentBgDataUri = INIT_DATA.bg_data_uri || "";

  // 인터랙션 모드 상태: "select" | "add_box" | "brush"
  let toolMode = "select";
  let eyedropperActive = false;
  let hasPendingMask = false;
  let isBusyInpaint = false;

  // ============================================================================
  // Undo / Redo 히스토리 스택 (최대 30단계)
  // ============================================================================
  const MAX_HISTORY = 30;
  let historyStack = [];
  let historyIdx = -1;

  function cloneBlocks(list) {
    return list.map((b) => ({
      ...b,
      bbox: b.bbox ? [...b.bbox] : [b.x1, b.y1, b.x2, b.y2],
    }));
  }

  function makeSnapshot() {
    return {
      blocks: cloneBlocks(blocks),
      selectedId,
      bgDataUri: currentBgDataUri,
    };
  }

  function pushHistory() {
    const snap = makeSnapshot();
    if (historyIdx < historyStack.length - 1) {
      historyStack = historyStack.slice(0, historyIdx + 1);
    }
    historyStack.push(snap);
    if (historyStack.length > MAX_HISTORY) {
      historyStack.shift();
    }
    historyIdx = historyStack.length - 1;
    syncHistoryButtons();
  }

  function syncHistoryButtons() {
    btnUndo.disabled = historyIdx <= 0;
    btnRedo.disabled = historyIdx < 0 || historyIdx >= historyStack.length - 1;
  }

  async function applySnapshot(snap) {
    const prevBg = currentBgDataUri;
    blocks = cloneBlocks(snap.blocks);
    selectedId = snap.selectedId;
    editingId = null;
    currentBgDataUri = snap.bgDataUri || currentBgDataUri;
    if (currentBgDataUri && currentBgDataUri !== prevBg) {
      bgImg.src = currentBgDataUri;
      // 서버 클린본 이미지도 함께 복원해 저장 시 일관성 보장
      try {
        await fetch(getApiBase() + "/api/editor/inpaint_patch", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            session_id: sessionId,
            mode: targetMode,
            page_index: pageIndex,
            patch_mode: "restore_image",
            image_data_uri: currentBgDataUri,
          }),
        });
      } catch (_) {}
    }
    clearMaskCanvas();
    renderBoxes();
    syncHistoryButtons();
  }

  async function doUndo() {
    if (historyIdx <= 0) return;
    historyIdx -= 1;
    await applySnapshot(historyStack[historyIdx]);
    showToast("되돌리기 완료 (" + (historyIdx + 1) + "/" + historyStack.length + ")");
  }

  async function doRedo() {
    if (historyIdx < 0 || historyIdx >= historyStack.length - 1) return;
    historyIdx += 1;
    await applySnapshot(historyStack[historyIdx]);
    showToast("다시실행 완료 (" + (historyIdx + 1) + "/" + historyStack.length + ")");
  }

  btnUndo.addEventListener("click", () => { doUndo(); });
  btnRedo.addEventListener("click", () => { doRedo(); });

  // ============================================================================
  // 토스트 & 스케일 / 툴바 동기화
  // ============================================================================
  let toastTimer = null;
  function showToast(msg, isError = false) {
    toast.textContent = msg;
    toast.classList.toggle("error", Boolean(isError));
    toast.classList.add("show");
    if (toastTimer) clearTimeout(toastTimer);
    toastTimer = setTimeout(() => toast.classList.remove("show"), isError ? 4000 : 2500);
  }

  function updateScale() {
    const rect = bgImg.getBoundingClientRect();
    if (rect.width > 0) {
      scale = rect.width / imgW;
    }
  }

  function getSelected() {
    return blocks.find((b) => b.id === selectedId) || null;
  }

  function setToolMode(nextMode) {
    if (editingId !== null) {
      commitInlineEdit();
    }
    toolMode = nextMode;
    if (toolMode !== "brush") {
      eyedropperActive = false;
      brushCursor.style.display = "none";
      clearMaskCanvas();
    }
    if (toolMode !== "add_box") {
      drawPreview.style.display = "none";
    }

    stage.classList.toggle("add-box-mode", toolMode === "add_box");
    stage.classList.toggle("brush-mode", toolMode === "brush");
    stage.classList.toggle("eyedropper-mode", toolMode === "brush" && eyedropperActive);

    btnAdd.classList.toggle("btn-toggle-active", toolMode === "add_box");
    btnAdd.textContent = toolMode === "add_box" ? "+ 말풍선 추가 중 (드래그)" : "+ 말풍선 추가";
    btnBrushMode.classList.toggle("btn-toggle-active", toolMode === "brush");
    btnBrushMode.textContent = toolMode === "brush" ? "지우개 브러시 ON" : "지우개 브러시";

    if (toolMode === "add_box") {
      modeStatus.textContent = "현재 모드: 말풍선 드래그 추가";
      hintBar.innerHTML =
        "<b>말풍선 추가 모드:</b> 캔버스 위에서 마우스를 드래그해 새 텍스트 박스를 그리세요. (Esc로 취소)";
    } else if (toolMode === "brush") {
      modeStatus.textContent = eyedropperActive
        ? "현재 모드: 스포이드 (배경 클릭)"
        : "현재 모드: 인페인팅 지우개 브러시";
      hintBar.innerHTML =
        "<b>지우개 브러시 모드:</b> 잔상이 남은 곳을 마우스로 문지르세요. 단색 덮기는 즉시 적용되며, LaMa 모드는 칠한 뒤 <b>[LaMa 영역 적용]</b>을 누르세요. (Ctrl+Z 되돌리기 지원)";
    } else {
      modeStatus.textContent = "현재 모드: 말풍선 편집";
      hintBar.innerHTML =
        "<b>조작법:</b> 클릭+드래그 = 위치 이동 &nbsp;|&nbsp; 핸들 드래그 = 크기 조절 &nbsp;|&nbsp; 휠 / A-·A+ = 폰트 크기(1px) &nbsp;|&nbsp; 더블클릭 = 대사 수정 &nbsp;|&nbsp; <b>Ctrl+Z / Ctrl+Y</b> = 되돌리기/다시실행 &nbsp;|&nbsp; Delete = 삭제";
    }
    syncBrushControls();
  }

  function syncBrushControls() {
    const isBrush = toolMode === "brush";
    const bMode = brushModeSelect.value;
    brushModeSelect.disabled = !isBrush || isBusyInpaint;
    brushSizeSlider.disabled = !isBrush || isBusyInpaint;
    brushColorPicker.disabled = !isBrush || bMode !== "solid_color" || isBusyInpaint;
    btnEyedropper.disabled = !isBrush || isBusyInpaint;
    btnEyedropper.classList.toggle("btn-toggle-active", isBrush && eyedropperActive);

    const isLama = isBrush && bMode === "lama";
    btnBrushApplyLama.style.display = isLama ? "inline-block" : "none";
    btnBrushClearMask.style.display = isLama ? "inline-block" : "none";
    btnBrushApplyLama.disabled = !isLama || !hasPendingMask || isBusyInpaint;
    btnBrushClearMask.disabled = !isLama || !hasPendingMask || isBusyInpaint;
    brushSizeVal.textContent = brushSizeSlider.value + "px";
  }

  function syncToolbar() {
    const sel = getSelected();
    if (sel) {
      btnDelete.disabled = false;
      fontSlider.disabled = false;
      btnFontDown.disabled = false;
      btnFontUp.disabled = false;
      colorPicker.disabled = false;
      styleSelect.disabled = false;
      fontSelect.disabled = false;
      angleSlider.disabled = false;
      btnToggleVertical.disabled = false;
      btnToggleVertical.classList.toggle("btn-toggle-active", Boolean(sel.vertical));
      btnToggleVertical.textContent = sel.vertical ? "세로쓰기 ON" : "가로/세로 전환";
      btnAiReplace.disabled = false;
      btnAiRestore.disabled = !sel.ai_replaced;
      fontSlider.value = sel.font_size;
      fontVal.textContent = sel.font_size + "px";
      colorPicker.value = /^#[0-9a-fA-F]{6}$/.test(sel.text_color || "") ? sel.text_color : "#000000";
      styleSelect.value = sel.style || "dialogue";
      if (sel.font_path && fontFamilyByPath[sel.font_path]) {
        fontSelect.value = sel.font_path;
      }
      angleSlider.value = Math.round(sel.angle || 0);
      angleVal.textContent = Math.round(sel.angle || 0) + "°";
    } else {
      btnDelete.disabled = true;
      fontSlider.disabled = true;
      btnFontDown.disabled = true;
      btnFontUp.disabled = true;
      colorPicker.disabled = true;
      styleSelect.disabled = true;
      fontSelect.disabled = true;
      angleSlider.disabled = true;
      btnToggleVertical.disabled = true;
      btnToggleVertical.classList.remove("btn-toggle-active");
      btnToggleVertical.textContent = "가로/세로 전환";
      btnAiReplace.disabled = true;
      btnAiRestore.disabled = true;
      fontVal.textContent = "--";
      angleVal.textContent = "0°";
    }
    syncHistoryButtons();
    syncBrushControls();
  }

  function buildTextShadow(strokeColor, strokeWidth) {
    if (!strokeColor || !strokeWidth || strokeWidth <= 0) return "none";
    const w = Math.max(1, Math.min(3, Math.round(strokeWidth * scale)));
    return [
      `${-w}px ${-w}px 0 ${strokeColor}`,
      `${w}px ${-w}px 0 ${strokeColor}`,
      `${-w}px ${w}px 0 ${strokeColor}`,
      `${w}px ${w}px 0 ${strokeColor}`,
      `0 ${-w}px 0 ${strokeColor}`,
      `0 ${w}px 0 ${strokeColor}`,
      `${-w}px 0 0 ${strokeColor}`,
      `${w}px 0 0 ${strokeColor}`,
    ].join(", ");
  }

  function commitInlineEdit() {
    if (editingId === null) return;
    const ta = stage.querySelector(".box-textarea");
    const blk = blocks.find((b) => b.id === editingId);
    let changed = false;
    if (ta && blk) {
      const nextVal = ta.value.trim();
      if (blk.translated !== nextVal) {
        blk.translated = nextVal;
        changed = true;
      }
    }
    editingId = null;
    if (changed) pushHistory();
    renderBoxes();
  }

  function renderBoxes() {
    updateScale();
    stage.querySelectorAll(".text-box").forEach((el) => el.remove());

    for (const blk of blocks) {
      const el = document.createElement("div");
      el.className =
        "text-box" +
        (blk.id === selectedId ? " selected" : "") +
        (blk.dark ? " dark-bg" : "") +
        (blk.vertical ? " vertical-mode" : "") +
        (blk.ai_replaced ? " ai-replaced" : "");
      el.dataset.id = String(blk.id);
      el.style.left = blk.x1 * scale + "px";
      el.style.top = blk.y1 * scale + "px";
      el.style.width = Math.max(20, (blk.x2 - blk.x1) * scale) + "px";
      el.style.height = Math.max(20, (blk.y2 - blk.y1) * scale) + "px";
      if (blk.angle && Math.abs(blk.angle) >= 0.5) {
        el.style.transform = `rotate(${blk.angle}deg)`;
      }

      const fam = fontFamilyByPath[blk.font_path] || "MangaSelectedFont";

      const badge = document.createElement("div");
      badge.className = "box-badge";
      badge.textContent = "#" + blk.id + " · " + (blk.style || "dialogue") + " (" + blk.font_size + "px)";
      el.appendChild(badge);

      if (blk.ai_replaced) {
        const pill = document.createElement("div");
        pill.className = "ai-pill";
        pill.textContent = "AI 이미지 교체됨";
        el.appendChild(pill);
      }

      if (blk.id === editingId) {
        el.classList.add("editing");
        const ta = document.createElement("textarea");
        ta.className = "box-textarea";
        ta.value = blk.translated;
        ta.style.fontSize = Math.max(9, blk.font_size * scale) + "px";
        ta.style.fontFamily = `"${fam}", "MangaSelectedFont", "Malgun Gothic", sans-serif`;
        ta.style.color = blk.text_color || "#000000";
        ta.addEventListener("mousedown", (e) => e.stopPropagation());
        ta.addEventListener("blur", () => commitInlineEdit());
        ta.addEventListener("keydown", (e) => {
          if (e.key === "Escape") {
            e.preventDefault();
            commitInlineEdit();
          }
        });
        el.appendChild(ta);
        setTimeout(() => {
          ta.focus();
          ta.select();
        }, 0);
      } else {
        const content = document.createElement("div");
        content.className = "box-content";
        content.textContent = blk.translated || "(빈 대사)";
        content.style.fontSize = Math.max(8, blk.font_size * scale) + "px";
        content.style.fontFamily = `"${fam}", "MangaSelectedFont", "Malgun Gothic", sans-serif`;
        content.style.color = blk.text_color || "#000000";
        content.style.textShadow = buildTextShadow(blk.stroke_color, blk.stroke_width);
        el.appendChild(content);

        // 8방향 리사이즈 핸들
        for (const dir of ["nw", "ne", "sw", "se", "n", "s", "w", "e"]) {
          const h = document.createElement("div");
          h.className = "handle " + dir;
          h.dataset.dir = dir;
          h.addEventListener("mousedown", (e) => startResize(e, blk, dir));
          el.appendChild(h);
        }
      }

      // 클릭 선택 및 드래그 이동
      el.addEventListener("mousedown", (e) => {
        if (toolMode !== "select") return;
        if (editingId === blk.id) return;
        if (e.target.classList.contains("handle")) return;
        e.stopPropagation();
        selectedId = blk.id;
        renderBoxes();
        startDrag(e, blk);
      });

      // 더블클릭 인라인 텍스트 편집
      el.addEventListener("dblclick", (e) => {
        if (toolMode !== "select") return;
        e.stopPropagation();
        selectedId = blk.id;
        editingId = blk.id;
        renderBoxes();
      });

      // 선택된 박스 위에서 마우스 휠로 1px 단위 폰트 크기 조절
      el.addEventListener(
        "wheel",
        (e) => {
          if (toolMode !== "select" || editingId === blk.id) return;
          e.preventDefault();
          e.stopPropagation();
          selectedId = blk.id;
          const delta = e.deltaY < 0 ? 1 : -1;
          const nextSz = Math.max(10, Math.min(80, blk.font_size + delta));
          if (nextSz !== blk.font_size) {
            blk.font_size = nextSz;
            pushHistory();
            renderBoxes();
          }
        },
        { passive: false }
      );

      stage.appendChild(el);
    }

    syncToolbar();
  }

  function startDrag(e, blk) {
    const startX = e.clientX;
    const startY = e.clientY;
    const origX1 = blk.x1,
      origY1 = blk.y1,
      origX2 = blk.x2,
      origY2 = blk.y2;
    const bw = origX2 - origX1,
      bh = origY2 - origY1;
    let moved = false;

    function onMove(ev) {
      const dx = (ev.clientX - startX) / scale;
      const dy = (ev.clientY - startY) / scale;
      let nx1 = Math.round(origX1 + dx);
      let ny1 = Math.round(origY1 + dy);
      nx1 = Math.max(0, Math.min(imgW - bw, nx1));
      ny1 = Math.max(0, Math.min(imgH - bh, ny1));
      if (nx1 !== blk.x1 || ny1 !== blk.y1) moved = true;
      blk.x1 = nx1;
      blk.y1 = ny1;
      blk.x2 = nx1 + bw;
      blk.y2 = ny1 + bh;
      const el = stage.querySelector(`.text-box[data-id="${blk.id}"]`);
      if (el) {
        el.style.left = blk.x1 * scale + "px";
        el.style.top = blk.y1 * scale + "px";
      }
    }
    function onUp() {
      window.removeEventListener("mousemove", onMove);
      window.removeEventListener("mouseup", onUp);
      if (moved) pushHistory();
    }
    window.addEventListener("mousemove", onMove);
    window.addEventListener("mouseup", onUp);
  }

  function startResize(e, blk, dir) {
    if (toolMode !== "select") return;
    e.stopPropagation();
    e.preventDefault();
    const startX = e.clientX;
    const startY = e.clientY;
    const orig = { x1: blk.x1, y1: blk.y1, x2: blk.x2, y2: blk.y2 };
    const minSize = 24;
    let resized = false;

    function onMove(ev) {
      const dx = (ev.clientX - startX) / scale;
      const dy = (ev.clientY - startY) / scale;
      let { x1, y1, x2, y2 } = orig;

      if (dir.includes("w")) x1 = Math.max(0, Math.min(x2 - minSize, Math.round(orig.x1 + dx)));
      if (dir.includes("e")) x2 = Math.min(imgW, Math.max(x1 + minSize, Math.round(orig.x2 + dx)));
      if (dir.includes("n")) y1 = Math.max(0, Math.min(y2 - minSize, Math.round(orig.y1 + dy)));
      if (dir.includes("s")) y2 = Math.min(imgH, Math.max(y1 + minSize, Math.round(orig.y2 + dy)));

      if (x1 !== blk.x1 || y1 !== blk.y1 || x2 !== blk.x2 || y2 !== blk.y2) resized = true;
      blk.x1 = x1;
      blk.y1 = y1;
      blk.x2 = x2;
      blk.y2 = y2;
      const el = stage.querySelector(`.text-box[data-id="${blk.id}"]`);
      if (el) {
        el.style.left = x1 * scale + "px";
        el.style.top = y1 * scale + "px";
        el.style.width = (x2 - x1) * scale + "px";
        el.style.height = (y2 - y1) * scale + "px";
      }
    }
    function onUp() {
      window.removeEventListener("mousemove", onMove);
      window.removeEventListener("mouseup", onUp);
      if (resized) pushHistory();
    }
    window.addEventListener("mousemove", onMove);
    window.addEventListener("mouseup", onUp);
  }

  // ============================================================================
  // 새 말풍선 텍스트 박스 드래그 생성
  // ============================================================================
  function createNewBox(x1, y1, x2, y2) {
    const nextId = blocks.reduce((m, b) => Math.max(m, b.id), 0) + 1;
    const rx1 = Math.max(0, Math.min(imgW - 30, Math.round(x1)));
    const ry1 = Math.max(0, Math.min(imgH - 30, Math.round(y1)));
    const rx2 = Math.max(rx1 + 30, Math.min(imgW, Math.round(x2)));
    const ry2 = Math.max(ry1 + 30, Math.min(imgH, Math.round(y2)));
    blocks.push({
      id: nextId,
      original: "",
      translated: "새 대사 입력",
      bbox: [rx1, ry1, rx2, ry2],
      x1: rx1,
      y1: ry1,
      x2: rx2,
      y2: ry2,
      font_size: 26,
      label: "text_bubble",
      style: "dialogue",
      font_path: styleFontsMap["dialogue"] || (availableFonts[0] ? availableFonts[0].path : ""),
      angle: 0,
      vertical: false,
      ai_replaced: false,
      dark: false,
      text_color: "#000000",
      stroke_color: null,
      stroke_width: 0,
    });
    selectedId = nextId;
    setToolMode("select");
    pushHistory();
    editingId = nextId;
    renderBoxes();
  }

  stage.addEventListener("mousedown", (e) => {
    if (toolMode === "brush") return;

    if (toolMode === "add_box") {
      e.preventDefault();
      e.stopPropagation();
      updateScale();
      const rect = bgImg.getBoundingClientRect();
      const sx = Math.max(0, Math.min(imgW, (e.clientX - rect.left) / scale));
      const sy = Math.max(0, Math.min(imgH, (e.clientY - rect.top) / scale));
      let curX = sx;
      let curY = sy;

      drawPreview.style.display = "block";
      drawPreview.style.left = sx * scale + "px";
      drawPreview.style.top = sy * scale + "px";
      drawPreview.style.width = "0px";
      drawPreview.style.height = "0px";

      function onMove(ev) {
        curX = Math.max(0, Math.min(imgW, (ev.clientX - rect.left) / scale));
        curY = Math.max(0, Math.min(imgH, (ev.clientY - rect.top) / scale));
        const lx = Math.min(sx, curX);
        const ly = Math.min(sy, curY);
        const lw = Math.abs(curX - sx);
        const lh = Math.abs(curY - sy);
        drawPreview.style.left = lx * scale + "px";
        drawPreview.style.top = ly * scale + "px";
        drawPreview.style.width = lw * scale + "px";
        drawPreview.style.height = lh * scale + "px";
      }

      function onUp() {
        window.removeEventListener("mousemove", onMove);
        window.removeEventListener("mouseup", onUp);
        drawPreview.style.display = "none";
        const lx = Math.min(sx, curX);
        const ly = Math.min(sy, curY);
        const lw = Math.abs(curX - sx);
        const lh = Math.abs(curY - sy);
        if (lw < 18 && lh < 18) {
          // 짧게 클릭만 한 경우 클릭 위치 중심으로 기본 크기 박스 생성
          const bw = Math.round(imgW * 0.18);
          const bh = Math.round(imgH * 0.10);
          createNewBox(sx - bw / 2, sy - bh / 2, sx + bw / 2, sy + bh / 2);
        } else {
          createNewBox(lx, ly, lx + Math.max(36, lw), ly + Math.max(30, lh));
        }
      }

      window.addEventListener("mousemove", onMove);
      window.addEventListener("mouseup", onUp);
      return;
    }

    // select 모드: 빈 공간 클릭 시 선택 해제
    if (editingId !== null) return;
    selectedId = null;
    renderBoxes();
  });

  // ============================================================================
  // 인페인팅 수동 지우개 브러시 (단색 덮기 + 스포이드 + LaMa 부분 재인페인팅)
  // ============================================================================
  function getStageCoords(ev) {
    updateScale();
    const rect = bgImg.getBoundingClientRect();
    const x = Math.max(0, Math.min(imgW, (ev.clientX - rect.left) / scale));
    const y = Math.max(0, Math.min(imgH, (ev.clientY - rect.top) / scale));
    return { x, y, clientRelX: ev.clientX - rect.left, clientRelY: ev.clientY - rect.top };
  }

  function sampleColorAt(imgX, imgY) {
    const tmp = document.createElement("canvas");
    tmp.width = imgW;
    tmp.height = imgH;
    const tctx = tmp.getContext("2d");
    tctx.drawImage(bgImg, 0, 0, imgW, imgH);
    const px = tctx.getImageData(
      Math.max(0, Math.min(imgW - 1, Math.round(imgX))),
      Math.max(0, Math.min(imgH - 1, Math.round(imgY))),
      1,
      1
    ).data;
    const hex =
      "#" +
      [px[0], px[1], px[2]]
        .map((v) => v.toString(16).padStart(2, "0"))
        .join("")
        .toUpperCase();
    return hex;
  }

  function drawBrushStroke(fromX, fromY, toX, toY) {
    const radius = Number(brushSizeSlider.value) / 2;
    const bMode = brushModeSelect.value;

    // 1) 실제 마스크(원본 해상도)에 흰색 스트로크 기록
    maskCtx.strokeStyle = "#FFFFFF";
    maskCtx.fillStyle = "#FFFFFF";
    maskCtx.lineWidth = radius * 2;
    maskCtx.lineCap = "round";
    maskCtx.lineJoin = "round";
    maskCtx.beginPath();
    maskCtx.moveTo(fromX, fromY);
    maskCtx.lineTo(toX, toY);
    maskCtx.stroke();

    // 2) 화면 프리뷰 캔버스에 시각적 피드백 표시
    if (bMode === "lama") {
      brushCtx.strokeStyle = "rgba(220, 38, 38, 0.55)";
    } else if (bMode === "solid_color") {
      brushCtx.strokeStyle = brushColorPicker.value || "#FFFFFF";
    } else {
      brushCtx.strokeStyle = "#FFFFFF";
    }
    brushCtx.lineWidth = radius * 2;
    brushCtx.lineCap = "round";
    brushCtx.lineJoin = "round";
    brushCtx.beginPath();
    brushCtx.moveTo(fromX, fromY);
    brushCtx.lineTo(toX, toY);
    brushCtx.stroke();

    hasPendingMask = true;
  }

  async function submitBrushPatch(patchMode, fillColorHex = "#FFFFFF") {
    if (isBusyInpaint) return;
    isBusyInpaint = true;
    syncBrushControls();
    const maskDataUri = maskCanvas.toDataURL("image/png");
    try {
      const resp = await fetch(getApiBase() + "/api/editor/inpaint_patch", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          session_id: sessionId,
          mode: targetMode,
          page_index: pageIndex,
          patch_mode: patchMode,
          mask_data_uri: maskDataUri,
          fill_color: fillColorHex,
        }),
      });
      const data = await resp.json().catch(() => ({}));
      if (!resp.ok || !data.ok) {
        throw new Error(data.detail || data.message || "HTTP " + resp.status);
      }
      if (data.cleaned_data_uri) {
        currentBgDataUri = data.cleaned_data_uri;
        bgImg.src = currentBgDataUri;
      }
      clearMaskCanvas();
      pushHistory();
      showToast(
        patchMode === "lama"
          ? "LaMa 부분 재인페인팅 완료! (Ctrl+Z로 되돌리기 가능)"
          : "단색 지우개 보정 완료! (Ctrl+Z로 되돌리기 가능)"
      );
      triggerParentRefresh();
    } catch (err) {
      showToast("브러시 보정 실패: " + (err && err.message ? err.message : String(err)), true);
    } finally {
      isBusyInpaint = false;
      syncBrushControls();
    }
  }

  let isDrawingBrush = false;
  let lastBrushX = 0;
  let lastBrushY = 0;

  brushCanvas.addEventListener("mousemove", (e) => {
    if (toolMode !== "brush") return;
    const pos = getStageCoords(e);
    if (!eyedropperActive) {
      const sz = Math.max(6, Number(brushSizeSlider.value) * scale);
      brushCursor.style.display = "block";
      brushCursor.style.width = sz + "px";
      brushCursor.style.height = sz + "px";
      brushCursor.style.left = pos.clientRelX + "px";
      brushCursor.style.top = pos.clientRelY + "px";
    } else {
      brushCursor.style.display = "none";
    }
    if (isDrawingBrush && !eyedropperActive) {
      drawBrushStroke(lastBrushX, lastBrushY, pos.x, pos.y);
      lastBrushX = pos.x;
      lastBrushY = pos.y;
    }
  });

  brushCanvas.addEventListener("mouseleave", () => {
    brushCursor.style.display = "none";
  });

  brushCanvas.addEventListener("mousedown", (e) => {
    if (toolMode !== "brush" || isBusyInpaint) return;
    e.preventDefault();
    e.stopPropagation();
    const pos = getStageCoords(e);

    if (eyedropperActive) {
      const sampled = sampleColorAt(pos.x, pos.y);
      brushColorPicker.value = sampled;
      brushModeSelect.value = "solid_color";
      eyedropperActive = false;
      stage.classList.remove("eyedropper-mode");
      modeStatus.textContent = "현재 모드: 인페인팅 지우개 브러시";
      syncBrushControls();
      showToast("배경색 추출 완료: " + sampled);
      return;
    }

    if (brushModeSelect.value !== "lama") {
      clearMaskCanvas();
    }
    isDrawingBrush = true;
    lastBrushX = pos.x;
    lastBrushY = pos.y;
    drawBrushStroke(pos.x, pos.y, pos.x + 0.1, pos.y + 0.1);
  });

  window.addEventListener("mouseup", () => {
    if (!isDrawingBrush) return;
    isDrawingBrush = false;
    const bMode = brushModeSelect.value;
    if (bMode === "solid_white") {
      submitBrushPatch("solid", "#FFFFFF");
    } else if (bMode === "solid_color") {
      submitBrushPatch("solid", brushColorPicker.value || "#FFFFFF");
    } else {
      syncBrushControls();
    }
  });

  btnBrushMode.addEventListener("click", () => {
    setToolMode(toolMode === "brush" ? "select" : "brush");
  });

  brushModeSelect.addEventListener("change", () => {
    clearMaskCanvas();
    if (brushModeSelect.value === "solid_white") {
      brushColorPicker.value = "#FFFFFF";
    }
    syncBrushControls();
  });

  brushSizeSlider.addEventListener("input", () => {
    brushSizeVal.textContent = brushSizeSlider.value + "px";
  });

  btnEyedropper.addEventListener("click", () => {
    if (toolMode !== "brush") return;
    eyedropperActive = !eyedropperActive;
    stage.classList.toggle("eyedropper-mode", eyedropperActive);
    modeStatus.textContent = eyedropperActive
      ? "현재 모드: 스포이드 (배경 클릭)"
      : "현재 모드: 인페인팅 지우개 브러시";
    syncBrushControls();
  });

  btnBrushApplyLama.addEventListener("click", () => {
    if (!hasPendingMask || isBusyInpaint) return;
    submitBrushPatch("lama");
  });

  btnBrushClearMask.addEventListener("click", () => {
    clearMaskCanvas();
  });

  // ============================================================================
  // 전역 단축키 (Ctrl+Z, Ctrl+Y / Ctrl+Shift+Z, Delete, Esc)
  // ============================================================================
  window.addEventListener("keydown", (e) => {
    const activeTag = document.activeElement ? document.activeElement.tagName : "";
    const isTyping = editingId !== null || activeTag === "TEXTAREA" || activeTag === "INPUT";

    if (e.key === "Escape") {
      if (toolMode !== "select") {
        setToolMode("select");
        return;
      }
    }

    if (isTyping) return;

    const mod = e.ctrlKey || e.metaKey;
    if (mod && e.key.toLowerCase() === "z") {
      e.preventDefault();
      if (e.shiftKey) {
        doRedo();
      } else {
        doUndo();
      }
      return;
    }
    if (mod && e.key.toLowerCase() === "y") {
      e.preventDefault();
      doRedo();
      return;
    }

    if ((e.key === "Delete" || e.key === "Backspace") && selectedId !== null && toolMode === "select") {
      e.preventDefault();
      blocks = blocks.filter((b) => b.id !== selectedId);
      selectedId = null;
      pushHistory();
      renderBoxes();
    }
  });

  // ============================================================================
  // 툴바 버튼 이벤트
  // ============================================================================
  btnAdd.addEventListener("click", () => {
    setToolMode(toolMode === "add_box" ? "select" : "add_box");
  });

  btnDelete.addEventListener("click", () => {
    if (selectedId === null) return;
    blocks = blocks.filter((b) => b.id !== selectedId);
    selectedId = null;
    pushHistory();
    renderBoxes();
  });

  function setFontSize(val, recordHistory = false) {
    const sel = getSelected();
    if (!sel) return;
    const nextSz = Math.max(10, Math.min(80, Number(val)));
    if (sel.font_size !== nextSz) {
      sel.font_size = nextSz;
      if (recordHistory) pushHistory();
      renderBoxes();
    }
  }
  btnFontDown.addEventListener("click", () => {
    const s = getSelected();
    if (s) setFontSize(s.font_size - 1, true);
  });
  btnFontUp.addEventListener("click", () => {
    const s = getSelected();
    if (s) setFontSize(s.font_size + 1, true);
  });
  fontSlider.addEventListener("input", (e) => setFontSize(e.target.value, false));
  fontSlider.addEventListener("change", () => pushHistory());

  colorPicker.addEventListener("input", (e) => {
    const sel = getSelected();
    if (!sel) return;
    sel.text_color = e.target.value.toUpperCase();
    renderBoxes();
  });
  colorPicker.addEventListener("change", () => pushHistory());

  styleSelect.addEventListener("change", (e) => {
    const sel = getSelected();
    if (!sel) return;
    const st = e.target.value;
    sel.style = st;
    if (styleFontsMap[st]) sel.font_path = styleFontsMap[st];
    if (st === "shout" || st === "sfx_heavy") {
      sel.stroke_width = Math.max(3, sel.stroke_width || 0);
      if (!sel.stroke_color) sel.stroke_color = "#FFFFFF";
    }
    pushHistory();
    renderBoxes();
  });

  fontSelect.addEventListener("change", (e) => {
    const sel = getSelected();
    if (!sel) return;
    sel.font_path = e.target.value;
    pushHistory();
    renderBoxes();
  });

  angleSlider.addEventListener("input", (e) => {
    const sel = getSelected();
    if (!sel) return;
    sel.angle = Number(e.target.value);
    renderBoxes();
  });
  angleSlider.addEventListener("change", () => pushHistory());

  btnToggleVertical.addEventListener("click", () => {
    const sel = getSelected();
    if (!sel) return;
    sel.vertical = !sel.vertical;
    if (sel.vertical) {
      sel.angle = 0;
      const pret = availableFonts.find((f) => /pretendard/i.test(f.name));
      if (pret) sel.font_path = pret.path;
      if (
        !sel.text_color ||
        sel.text_color.toUpperCase() === "#000000" ||
        sel.text_color.toUpperCase() === "#111111"
      ) {
        sel.text_color = "#222222";
      }
    }
    pushHistory();
    renderBoxes();
  });

  // [AI로 자연스럽게 교체] -> POST /api/editor/ai-replace
  btnAiReplace.addEventListener("click", async () => {
    const sel = getSelected();
    if (!sel) return;
    btnAiReplace.disabled = true;
    const prev = btnAiReplace.textContent;
    btnAiReplace.textContent = "AI 교체 중...";
    try {
      const resp = await fetch(getApiBase() + "/api/editor/ai-replace", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          session_id: sessionId,
          mode: targetMode,
          page_index: pageIndex,
          box_id: sel.id,
          translated_text: sel.translated,
          prompt_hint: "",
        }),
      });
      const data = await resp.json().catch(() => ({}));
      if (!resp.ok || !data.ok) {
        throw new Error(data.detail || data.message || "HTTP " + resp.status);
      }
      sel.ai_replaced = true;
      if (data.cleaned_data_uri) {
        currentBgDataUri = data.cleaned_data_uri;
        bgImg.src = currentBgDataUri;
      }
      pushHistory();
      renderBoxes();
      showToast("AI 교체 완료! (배경과 자연스럽게 합성됨)", false);
      triggerParentRefresh();
    } catch (err) {
      showToast("AI 교체 실패: " + (err && err.message ? err.message : String(err)), true);
    } finally {
      btnAiReplace.textContent = prev;
      syncToolbar();
    }
  });

  // [원본 복구] -> POST /api/editor/ai-restore
  btnAiRestore.addEventListener("click", async () => {
    const sel = getSelected();
    if (!sel) return;
    btnAiRestore.disabled = true;
    try {
      const resp = await fetch(getApiBase() + "/api/editor/ai-restore", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          session_id: sessionId,
          mode: targetMode,
          page_index: pageIndex,
          box_id: sel.id,
        }),
      });
      const data = await resp.json().catch(() => ({}));
      if (!resp.ok || !data.ok) {
        throw new Error(data.detail || data.message || "HTTP " + resp.status);
      }
      sel.ai_replaced = false;
      if (data.cleaned_data_uri) {
        currentBgDataUri = data.cleaned_data_uri;
        bgImg.src = currentBgDataUri;
      }
      pushHistory();
      renderBoxes();
      showToast("원본 클린본으로 복구 완료!", false);
      triggerParentRefresh();
    } catch (err) {
      showToast("복구 실패: " + (err && err.message ? err.message : String(err)), true);
    } finally {
      syncToolbar();
    }
  });

  // [편집 내용 적용/저장] -> FastAPI POST /api/editor/save
  btnApply.addEventListener("click", async () => {
    if (editingId !== null) {
      commitInlineEdit();
    }

    const exported = blocks.map((b) => ({
      id: b.id,
      original: b.original,
      translated: b.translated,
      bbox: b.bbox,
      typeset_box: [Math.round(b.x1), Math.round(b.y1), Math.round(b.x2), Math.round(b.y2)],
      font_size: Math.round(b.font_size),
      label: b.label,
      style: b.style || "dialogue",
      font_path: b.font_path || null,
      angle: Number(b.angle || 0),
      vertical: Boolean(b.vertical || false),
      ai_replaced: Boolean(b.ai_replaced || false),
      text_color: b.text_color || "#000000",
      stroke_color: b.stroke_color || null,
      stroke_width: Number(b.stroke_width ?? 0),
      manual_override: true,
    }));

    btnApply.disabled = true;
    const prevLabel = btnApply.textContent;
    btnApply.textContent = "저장 중...";

    try {
      const resp = await fetch(getApiBase() + "/api/editor/save", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          session_id: sessionId,
          mode: targetMode,
          page_index: pageIndex,
          boxes: exported,
        }),
      });
      const data = await resp.json().catch(() => ({}));
      if (!resp.ok || !data.ok) {
        throw new Error(data.detail || data.message || "HTTP " + resp.status);
      }

      showToast("저장 완료! (" + data.rendered_count + "개 말풍선 반영)", false);
      triggerParentRefresh();
    } catch (err) {
      showToast("저장 실패: " + (err && err.message ? err.message : String(err)), true);
    } finally {
      btnApply.disabled = false;
      btnApply.textContent = prevLabel;
    }
  });

  bgImg.onload = () => {
    renderBoxes();
  };
  window.addEventListener("resize", () => renderBoxes());

  clearMaskCanvas();
  pushHistory(); // 초기 상태(0단계) 기록
  bgImg.src = currentBgDataUri;
})();
