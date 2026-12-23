const paths = {
  mountain: "M2 19 9 5l5 10 3-6 5 10H2M6 11l3 2 3-2",
  layers: "M2 7 12 2l10 5-10 5zM2 12l10 5 10-5M2 17l10 5 10-5",
  camera: "M3 7h4l2-3h6l2 3h4v13H3z M16 13a4 4 0 1 1-8 0 4 4 0 1 1 8 0",
  orbit: "M20 5C14 0-2 16 4 20s22-11 16-15ZM8 4a9 9 0 0 0-4 6m12 10a9 9 0 0 0 4-6M14 12a2 2 0 1 1-4 0 2 2 0 1 1 4 0",
  focus: "M3 9V3h6m6 0h6v6m0 6v6h-6m-6 0H3v-6 M15 12a3 3 0 1 1-6 0 3 3 0 1 1 6 0",
  map: "M2 6 9 3l6 3 7-3v15l-7 3-6-3-7 3z M9 3v15m6-12v15",
  route: "M8 6h9a3 3 0 0 1 0 6H7a3 3 0 0 0 0 6h9M8 6a2.5 2.5 0 1 1-5 0 2.5 2.5 0 1 1 5 0M21 18a2.5 2.5 0 1 1-5 0 2.5 2.5 0 1 1 5 0",
  weather: "M6 15a4.5 4.5 0 0 1 0-9 6.5 6.5 0 0 1 12 1 4 4 0 1 1 0 8H6M8 18l-1 2m6-2-2 4m7-4-1 2",
  wind: "M3 8h8a3 3 0 1 0-3-3M2 12h17a3 3 0 1 0-3-3M4 16h9a3 3 0 1 1-3 3",
  tag: "M3 3h9l10 10-9 9L3 12zM8 8h.1",
  expand: "M3 9V3h6m6 0h6v6m0 6v6h-6m-6 0H3v-6",
  play: "M6 4 20 12 6 20z", pause: "M7 5h2v14H7zm8 0h2v14h-2z",
  step: "M4 5 14 12 4 19zM19 5v14",
  drone: "M5 5l14 14M19 5 5 19M8 5a3 3 0 1 1-6 0 3 3 0 1 1 6 0M22 5a3 3 0 1 1-6 0 3 3 0 1 1 6 0M8 19a3 3 0 1 1-6 0 3 3 0 1 1 6 0M22 19a3 3 0 1 1-6 0 3 3 0 1 1 6 0M9 9h6v6H9z",
  flight: "M3 10 21 3l-7 18-3-8-8-3zM11 13 21 3",
  train: "M6 4l13 8-13 8V4zm0 8h13M8 4a2 2 0 1 1-4 0 2 2 0 1 1 4 0M8 20a2 2 0 1 1-4 0 2 2 0 1 1 4 0M21 12a2 2 0 1 1-4 0 2 2 0 1 1 4 0",
  pulse: "M2 12h5L10 3l4 18 3-9h5",
  power: "M12 2v10M6 5a9 9 0 1 0 12 0",
  up: "M4 20h16M12 16V3m-6 6 6-6 6 6",
  down: "M4 21h16M12 3v13m-6-6 6 6 6-6",
  upload: "M3 15v5h18v-5M12 15V3m-6 6 6-6 6 6",
  home: "M3 10 12 3l9 7v11h-6v-7H9v7H3z",
  reset: "M3 4v6h6M4 9a9 9 0 1 1 1 8",
  edit: "M3 21l1-6L17 2l5 5L9 20zM13 6l5 5",
  close: "M5 5l14 14M19 5 5 19", terminal: "M3 5l7 7-7 7m9-1h9", chevron: "M5 15l7-7 7 7",
  speed: "M3 18a10 10 0 1 1 18 0M12 14l5-6M5 18h14",
  heading: "M12 2l9 20-9-5-9 5z",
  battery: "M2 6h17v12H2zm20 4v4M6 10v4m4-4v4m4-4v4",
};
export function icon(name) {
  const fill = ["play","pause","step"].includes(name) ? "currentColor" : "none";
  return `<svg aria-hidden="true" width="17" height="17" viewBox="0 0 24 24" stroke="currentColor" stroke-linecap="round" stroke-linejoin="round" stroke-width="1.7" fill="${fill}"><path d="${paths[name]}"/></svg>`;
}
document.querySelectorAll("[data-icon]").forEach(el => el.outerHTML = icon(el.dataset.icon));
