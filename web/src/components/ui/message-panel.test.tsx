import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";

import { MessagePanel } from "./message-panel";

describe("MessagePanel", () => {
  it("shows the heading, the text and a link back to the store", () => {
    render(
      <MessagePanel kicker="404" title="We can't find that page">
        The link may be wrong.
      </MessagePanel>,
    );
    expect(
      screen.getByRole("heading", {
        level: 1,
        name: "We can't find that page",
      }),
    ).toBeInTheDocument();
    expect(screen.getByText("404")).toBeInTheDocument();
    expect(screen.getByText("The link may be wrong.")).toBeInTheDocument();
    expect(
      screen.getByRole("link", { name: "Back to the store" }),
    ).toHaveAttribute("href", "/");
  });

  it("can point the way back somewhere else and add buttons", () => {
    render(
      <MessagePanel
        title="Something went wrong"
        homeHref="/admin"
        homeLabel="Back to overview"
        actions={<button type="button">Try again</button>}
      >
        Please try again.
      </MessagePanel>,
    );
    expect(
      screen.getByRole("link", { name: "Back to overview" }),
    ).toHaveAttribute("href", "/admin");
    expect(
      screen.getByRole("button", { name: "Try again" }),
    ).toBeInTheDocument();
  });
});
