for (const box of document.querySelectorAll(".citation-box")) {
  const copyButton = box.querySelector("button");
  const citation = box.querySelector("code");
  const defaultText = copyButton.textContent;
  let resetTimer;

  copyButton.addEventListener("click", async () => {
    clearTimeout(resetTimer);

    try {
      await navigator.clipboard.writeText(citation.textContent.trim());
      copyButton.textContent = "Copied";
      resetTimer = setTimeout(() => { copyButton.textContent = defaultText; }, 1800);
    } catch {
      const range = document.createRange();
      range.selectNodeContents(citation);
      const selection = window.getSelection();
      selection.removeAllRanges();
      selection.addRange(range);
      copyButton.textContent = "BibTeX selected";
    }
  });
}
