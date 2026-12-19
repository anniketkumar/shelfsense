import { fireEvent, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import AdminError from "./admin/(console)/error";
import StoreError from "./error";

describe("error pages", () => {
  const quiet = vi.spyOn(console, "error").mockImplementation(() => {});
  afterEach(() => {
    quiet.mockClear();
  });

  it("the store error page explains and retries", () => {
    const retry = vi.fn();
    render(<StoreError error={new Error("boom")} retry={retry} />);
    expect(
      screen.getByRole("heading", { level: 1, name: "Something went wrong" }),
    ).toBeInTheDocument();
    expect(
      screen.getByRole("link", { name: "Back to the store" }),
    ).toHaveAttribute("href", "/");
    fireEvent.click(screen.getByRole("button", { name: "Try again" }));
    expect(retry).toHaveBeenCalledOnce();
    expect(quiet).toHaveBeenCalled();
  });

  it("the admin error page leads back to the overview", () => {
    const retry = vi.fn();
    render(<AdminError error={new Error("boom")} retry={retry} />);
    expect(
      screen.getByRole("link", { name: "Back to overview" }),
    ).toHaveAttribute("href", "/admin");
    fireEvent.click(screen.getByRole("button", { name: "Try again" }));
    expect(retry).toHaveBeenCalledOnce();
  });
});
