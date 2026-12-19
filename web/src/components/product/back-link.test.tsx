import { fireEvent, render, screen } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";

const back = vi.fn();
vi.mock("next/navigation", () => ({ useRouter: () => ({ back }) }));

const { BackLink } = await import("./back-link");

function setReferrer(value: string) {
  Object.defineProperty(document, "referrer", { value, configurable: true });
}

beforeEach(() => {
  back.mockReset();
  window.history.pushState({}, "", "/product/1"); // history.length >= 2
});

describe("BackLink", () => {
  it("points at the home page", () => {
    render(<BackLink />);
    expect(screen.getByRole("link", { name: /Back/ })).toHaveAttribute(
      "href",
      "/",
    );
  });

  it("goes back when the visitor came from this store", () => {
    setReferrer(`${window.location.origin}/`);
    render(<BackLink />);
    fireEvent.click(screen.getByRole("link", { name: /Back/ }));
    expect(back).toHaveBeenCalledOnce();
  });

  it("opens the home page when the visitor came from another site", () => {
    setReferrer("https://elsewhere.test/");
    render(<BackLink />);
    fireEvent.click(screen.getByRole("link", { name: /Back/ }));
    expect(back).not.toHaveBeenCalled();
  });
});
