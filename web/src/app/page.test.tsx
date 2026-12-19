import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";

import Home from "./page";

describe("home page", () => {
  it("shows the shop name", () => {
    render(<Home />);
    expect(screen.getByText("shelfsense")).toBeInTheDocument();
  });
});
