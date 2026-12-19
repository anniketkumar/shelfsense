// Adds matchers such as toBeInTheDocument() to expect().
import "@testing-library/jest-dom/vitest";
import { cleanup } from "@testing-library/react";
import { afterEach } from "vitest";

// Remove what each test rendered, so the next test starts with an empty page.
// (Testing Library only does this by itself when Vitest globals are on.)
afterEach(() => {
  cleanup();
});
