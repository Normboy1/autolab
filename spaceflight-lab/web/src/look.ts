// Which colour belongs to what, everywhere on the page.
export const OBJECT_COLOR: Record<string, string> = { "25544": "#f2b134", "20580": "#4fb8a8", "48274": "#c58bea", labsat: "#6da7ec" };
export const SHORT: Record<string, string> = { "25544": "Space station", "20580": "Hubble", "48274": "Tiangong", labsat: "LabSat-1" };
export const time = (ms: number) => new Date(ms).toISOString().slice(11, 19);
export const hour = (ms: number) => new Date(ms).toISOString().slice(11, 16);
