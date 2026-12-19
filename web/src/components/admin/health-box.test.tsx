import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";

import { HealthBox } from "./health-box";

describe("HealthBox", () => {
  it("shows what /ready says", () => {
    render(
      <HealthBox
        ready={{
          ready: true,
          checks: { models: true, redis: false, mysql: true },
          serving_mode: "popularity_only",
        }}
      />,
    );
    expect(screen.getByText("Models loaded").nextSibling).toHaveTextContent(
      "Yes",
    );
    expect(screen.getByText("Redis").nextSibling).toHaveTextContent("Down");
    expect(screen.getByText("MySQL").nextSibling).toHaveTextContent("Up");
    expect(screen.getByText("Best sellers only")).toBeInTheDocument();
  });

  it("says when the API does not answer", () => {
    render(<HealthBox ready={null} />);
    expect(screen.getByText("The API is not answering.")).toBeInTheDocument();
  });
});
