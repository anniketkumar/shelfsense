import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";

import { KpiCard } from "./kpi-card";

describe("KpiCard", () => {
  it("shows label, value and note", () => {
    render(<KpiCard label="p95 latency" value="44 ms" note="/v1/recommend" />);
    expect(screen.getByText("p95 latency")).toBeInTheDocument();
    expect(screen.getByText("44 ms")).toBeInTheDocument();
    expect(screen.getByText("/v1/recommend")).toBeInTheDocument();
  });

  it("shows a dash when there is no value yet", () => {
    render(<KpiCard label="Exploration share" value={null} />);
    expect(screen.getByText("–")).toBeInTheDocument();
  });
});
