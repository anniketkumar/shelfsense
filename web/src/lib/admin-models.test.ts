import { describe, expect, it } from "vitest";

import {
  componentDescription,
  componentLabel,
  formatPromoted,
  mlflowVersionUrl,
} from "./admin-models";

describe("mlflowVersionUrl", () => {
  it("points at the version's page in the MLflow UI", () => {
    expect(mlflowVersionUrl("http://localhost:5000", "ranker", "2")).toBe(
      "http://localhost:5000/#/models/ranker/versions/2",
    );
  });

  it("drops a trailing slash and escapes the name", () => {
    expect(mlflowVersionUrl("https://ml.example/", "a b", "3")).toBe(
      "https://ml.example/#/models/a%20b/versions/3",
    );
  });
});

describe("formatPromoted", () => {
  it("shows the date and time in UTC", () => {
    expect(formatPromoted("2026-12-13T06:02:00Z")).toBe(
      "13 Dec 2026, 06:02 UTC",
    );
    expect(formatPromoted("2026-12-19T23:30:00-02:00")).toBe(
      "20 Dec 2026, 01:30 UTC",
    );
  });
});

describe("component names", () => {
  it("has a label and a description for each component", () => {
    for (const name of ["retriever", "ranker", "bandit-policy"] as const) {
      expect(componentLabel(name)).not.toBe("");
      expect(componentDescription(name)).not.toBe("");
    }
    expect(componentLabel("bandit-policy")).toBe("Bandit policy");
  });
});
