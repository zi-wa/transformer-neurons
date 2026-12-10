import * as THREE from "three";

const Gap = 1;
const point = new THREE.Vector3();

// DOM labels pinned to world points: `anchor` puts the label before (left of), after, above or below its point. Each frame they are placed in priority order and a label that would overlap
// one already placed is hidden, so the selected sheet always keeps its words.
export function createLabels(overlay) {
  let items = [];

  const add = ({ html, position, anchor, className, priority = 0, sheet = -1, onClick }) => {
    const el = document.createElement(onClick ? "button" : "div");
    el.className = `label ${className}`;
    el.innerHTML = html;
    if (onClick) el.addEventListener("click", onClick);
    overlay.appendChild(el);
    const item = { el, position, anchor, priority, sheet, size: null, shown: true, transform: "", opacity: "" };
    items.push(item);
    return item;
  };

  const clear = () => {
    for (const item of items) item.el.remove();
    items = [];
  };

  const remove = (list) => {
    const gone = new Set(list);
    for (const item of list) item.el.remove();
    items = items.filter((item) => !gone.has(item));
  };

  const restyle = (item, className) => {
    item.el.className = `label ${className}`;
    item.size = null;
  };

  // Labels fade with `fade(z)`, in tenths so the style is not rewritten every frame.
  const place = (camera, width, height, shows, fade) => {
    const placed = [];
    items.sort((a, b) => b.priority - a.priority);
    for (const item of items) {
      point.set(...item.position).project(camera);
      let visible = shows(item) && point.z < 1 && Math.abs(point.x) < 1.2 && Math.abs(point.y) < 1.2;
      if (visible) {
        if (!item.size) item.size = [item.el.offsetWidth, item.el.offsetHeight];
        const [w, h] = item.size;
        const sx = (point.x + 1) * width / 2;
        const sy = (1 - point.y) * height / 2;
        const left = item.anchor === "before" ? sx - w - 6 : item.anchor === "after" ? sx + 6 : sx - w / 2;
        const top = item.anchor === "below" ? sy + 6 : item.anchor === "above" ? sy - h - 6 : sy - h / 2;
        const box = [left - Gap, top - Gap, left + w + Gap, top + h + Gap];
        visible = !placed.some((other) => box[0] < other[2] && other[0] < box[2] && box[1] < other[3] && other[1] < box[3]);
        if (visible) {
          placed.push(box);
          const transform = `translate(${Math.round(left)}px, ${Math.round(top)}px)`;
          if (transform !== item.transform) {
            item.el.style.transform = transform;
            item.transform = transform;
          }
          const opacity = (Math.round(10 * fade(item.position[2])) / 10).toString();
          if (opacity !== item.opacity) {
            item.el.style.opacity = opacity;
            item.opacity = opacity;
          }
        }
      }
      if (visible !== item.shown) {
        item.el.style.visibility = visible ? "visible" : "hidden";
        item.shown = visible;
      }
    }
  };

  return { add, clear, remove, restyle, place };
}
