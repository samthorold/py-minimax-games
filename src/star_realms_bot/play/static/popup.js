// A tile's full rules text (its .details popup), placed in the window when
// the tile is hovered or tapped (#255). The popup is position: fixed, so no
// zone's overflow clips it; this puts it above the tile, or below when there
// is no room above, or beside when there is room for neither, and always
// inside the window. It never overlaps the tile, so never covers its buttons.
(function () {
  var GAP = 4;
  var MARGIN = 6;

  function clamp(value, low, high) {
    return Math.max(low, Math.min(value, high));
  }

  function place(tile) {
    var popup = tile.querySelector(":scope > .details");
    if (!popup) return;
    popup.style.visibility = "hidden";
    popup.style.display = "block";
    var r = tile.getBoundingClientRect();
    var w = popup.offsetWidth;
    var h = popup.offsetHeight;
    var W = document.documentElement.clientWidth;
    var H = document.documentElement.clientHeight;
    var left = clamp(r.left, MARGIN, W - w - MARGIN);
    var top;
    if (r.top - GAP - h >= MARGIN) {
      top = r.top - GAP - h;
    } else if (r.bottom + GAP + h <= H - MARGIN) {
      top = r.bottom + GAP;
    } else {
      top = clamp(r.top, MARGIN, H - h - MARGIN);
      left = r.right + GAP + w <= W - MARGIN ? r.right + GAP : r.left - GAP - w;
    }
    popup.style.left = left + "px";
    popup.style.top = top + "px";
    popup.style.display = "";
    popup.style.visibility = "";
  }

  function onEnter(event) {
    var tile = event.target.closest && event.target.closest(".tile");
    if (tile) place(tile);
  }

  document.addEventListener("mouseover", onEnter);
  document.addEventListener("focusin", onEnter);
})();
