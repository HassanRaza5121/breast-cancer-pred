export const GROUPS = [
  { key: "mean", title: "Mean values", hint: "Average over all cell nuclei in the sample" },
  { key: "se", title: "Standard error", hint: "Variation of each measurement" },
  { key: "worst", title: "Worst values", hint: "Mean of the three largest values" },
];

export const groupOf = (name) => name.split("_").pop(); // radius_mean -> mean

export const labelOf = (name) =>
  name.split("_").slice(0, -1).join(" ").replace(/^\w/, (c) => c.toUpperCase());

/** Convert form strings to numbers. Returns {values, errors}. */
export function parseForm(raw, featureNames) {
  const values = {};
  const errors = {};
  for (const f of featureNames) {
    const s = (raw[f] ?? "").toString().trim();
    if (s === "") { errors[f] = "Required"; continue; }
    const n = Number(s);
    if (!Number.isFinite(n)) errors[f] = "Must be a number";
    else if (n < 0) errors[f] = "Cannot be negative";
    else values[f] = n;
  }
  return { values, errors };
}
