const copyButton = document.querySelector('#copy-citation');
const bibtex = document.querySelector('#bibtex');
const copyStatus = document.querySelector('#copy-status');

if (navigator.clipboard) {
  copyButton.hidden = false;
  copyButton.addEventListener('click', async () => {
    copyStatus.textContent = '';
    try {
      await navigator.clipboard.writeText(bibtex.textContent.trim());
      copyStatus.textContent = 'BibTeX copied.';
    } catch {
      copyStatus.textContent = 'Select the BibTeX text to copy it.';
    }
  });
}
