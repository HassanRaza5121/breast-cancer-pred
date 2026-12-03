import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { vi } from "vitest";
import App from "./App";
import { parseForm } from "./features";

const info = {
  model_name: "Logistic Regression", model_version: "2026.01.01", n_train_rows: 569,
  feature_names: ["radius_mean", "radius_se", "radius_worst"],
  test_metrics: { recall: 0.95, precision: 0.97, roc_auc: 0.99 },
  test_metrics_ci95: { recall: [0.87, 1.0] },
};
const samples = { benign: { radius_mean: 12, radius_se: 0.3, radius_worst: 14 }, malignant: { radius_mean: 20, radius_se: 0.6, radius_worst: 25 } };
const prediction = { probability_malignant: 0.97, prediction: "malignant", risk_band: "high", threshold: 0.28, model_version: "x", warnings: [], disclaimer: "demo only" };

function mockFetch(predictResponse) {
  global.fetch = vi.fn((url) => {
    if (url.endsWith("/model-info")) return Promise.resolve({ ok: true, json: () => Promise.resolve(info) });
    if (url.endsWith("/samples")) return Promise.resolve({ ok: true, json: () => Promise.resolve(samples) });
    return Promise.resolve(predictResponse);
  });
}

test("parseForm flags empty, non-numeric and negative values", () => {
  const { values, errors } = parseForm({ a: "1.5", b: "", c: "x", d: "-2" }, ["a", "b", "c", "d"]);
  expect(values).toEqual({ a: 1.5 });
  expect(errors).toEqual({ b: "Required", c: "Must be a number", d: "Cannot be negative" });
});

test("sample -> analyze shows high-risk result", async () => {
  mockFetch({ ok: true, json: () => Promise.resolve(prediction) });
  render(<App />);
  await userEvent.click(await screen.findByText("Typical malignant"));
  await userEvent.click(screen.getByRole("button", { name: "Analyze" }));
  expect(await screen.findByText(/High risk/)).toBeInTheDocument();
  expect(screen.getByRole("img", { name: /Probability of malignancy 97\.0%/ })).toBeInTheDocument();
});

test("shows server validation error", async () => {
  mockFetch({ ok: false, status: 422, json: () => Promise.resolve({ detail: "missing features: ['radius_mean']" }) });
  render(<App />);
  await userEvent.click(await screen.findByText("Typical benign"));
  await userEvent.click(screen.getByRole("button", { name: "Analyze" }));
  expect(await screen.findByRole("alert")).toHaveTextContent("missing features");
});

test("shows friendly message when API is down", async () => {
  global.fetch = vi.fn(() => Promise.reject(new Error("net")));
  render(<App />);
  await waitFor(() => expect(screen.getByRole("alert")).toHaveTextContent(/Cannot reach the server/));
});

test("blocks submit and highlights empty fields", async () => {
  mockFetch({ ok: true, json: () => Promise.resolve(prediction) });
  render(<App />);
  await userEvent.click(await screen.findByRole("button", { name: "Analyze" }));
  expect(await screen.findByText("Please fix the highlighted fields.")).toBeInTheDocument();
});