(function () {
  'use strict';

  // Configuration
  const CONFIG = {
    debounceMs: 150,
    maxResults: 8,
    minChars: 2,
    fuseOptions: {
      keys: [
        { name: 'id', weight: 2.0 },
        { name: 'title', weight: 1.5 },
        { name: 'source', weight: 0.8 },
        { name: 'pathology', weight: 1.0 },
        { name: 'modality', weight: 1.0 },
        { name: 'type', weight: 1.0 },
        { name: 'recordModality', weight: 0.9 },
        // Enriched index fields (prepare_summary_tables.py) — task
        // names double as the closest searchable proxy for BIDS events.
        { name: 'taskNames', weight: 1.2 },
        { name: 'author', weight: 1.0 },
        { name: 'canonical', weight: 1.0 },
      ],
      threshold: 0.4,
      distance: 100,
      ignoreLocation: true,
      includeMatches: true,
      includeScore: true,
      minMatchCharLength: 2,
    },
  };

  let fuse = null;
  let searchIndex = [];
  let dropdownEl = null;
  let input;
  let selectedIndex = -1;

  // Utility: debounce function calls
  function debounce(fn, ms) {
    let timer = null;
    return function (...args) {
      clearTimeout(timer);
      timer = setTimeout(() => fn.apply(this, args), ms);
    };
  }

  // Utility: escape HTML to prevent XSS
  function escapeHtml(str) {
    const div = document.createElement('div');
    div.textContent = str;
    return div.innerHTML.replace(/"/g, '&quot;');
  }

  // Highlight matched text with <mark> tags
  function highlightMatches(text, indices) {
    if (!indices || !indices.length || !text) return escapeHtml(text || '');

    const sorted = [...indices].sort((a, b) => a[0] - b[0]);
    const merged = [];
    for (const [start, end] of sorted) {
      if (merged.length && start <= merged[merged.length - 1][1] + 1) {
        merged[merged.length - 1][1] = Math.max(merged[merged.length - 1][1], end);
      } else {
        merged.push([start, end]);
      }
    }

    let result = '';
    let lastEnd = 0;
    for (const [start, end] of merged) {
      result += escapeHtml(text.slice(lastEnd, start));
      result += `<mark class="hf-highlight">${escapeHtml(text.slice(start, end + 1))}</mark>`;
      lastEnd = end + 1;
    }
    result += escapeHtml(text.slice(lastEnd));
    return result;
  }

  // Get match indices for a specific key from Fuse.js results
  function getMatchIndicesForKey(matches, key) {
    if (!matches) return null;
    const match = matches.find(m => m.key === key);
    return match ? match.indices : null;
  }

  // Create the dropdown container
  function createDropdown(inputEl) {
    const wrapper = inputEl.closest('.hf-search-input-wrap') || inputEl.parentElement;

    const dropdown = document.createElement('div');
    dropdown.id = 'hf-options';
    dropdown.className = 'hf-autocomplete-dropdown';
    dropdown.setAttribute('role', 'listbox');
    dropdown.setAttribute('aria-label', 'Search suggestions');
    dropdown.style.display = 'none';

    wrapper.appendChild(dropdown);
    return dropdown;
  }

  // Render a single search result item
  function renderResult(result, index) {
    const item = result.item;
    const matches = result.matches || [];

    const idIndices = getMatchIndicesForKey(matches, 'id');
    const titleIndices = getMatchIndicesForKey(matches, 'title');

    const idHtml = highlightMatches(item.id.toUpperCase(), idIndices);
    const titleHtml = item.title
      ? highlightMatches(item.title, titleIndices)
      : '<em>Untitled dataset</em>';

    // Build tags
    const tags = [];
    if (item.source) {
      tags.push(`<span class="hf-tag hf-tag-source">${escapeHtml(item.source)}</span>`);
    }
    if (item.recordModality && item.recordModality.length) {
      item.recordModality.slice(0, 2).forEach(mod => {
        tags.push(`<span class="hf-tag hf-tag-modality">${escapeHtml(mod)}</span>`);
      });
    }
    if (item.pathology && item.pathology.length) {
      item.pathology.slice(0, 1).forEach(path => {
        tags.push(`<span class="hf-tag hf-tag-pathology">${escapeHtml(path)}</span>`);
      });
    }

    // Stats line
    const stats = [];
    if (item.subjects) stats.push(`${item.subjects} subjects`);
    if (item.records) stats.push(`${item.records} recordings`);
    if (item.size) stats.push(escapeHtml(item.size));

    return `
      <a href="${escapeHtml(item.url)}" id="hf-result-${index}" tabindex="-1"
         class="hf-autocomplete-item"
         role="option"
         data-index="${index}"
         aria-selected="false">
        <div class="hf-ac-header">
          <span class="hf-ac-id">${idHtml}</span>
          <div class="hf-ac-tags">${tags.join('')}</div>
        </div>
        <div class="hf-ac-title">${titleHtml}</div>
        ${stats.length ? `<div class="hf-ac-stats">${stats.join(' · ')}</div>` : ''}
      </a>
    `;
  }

  function hideDropdown() {
    dropdownEl.style.display = 'none';
    input.setAttribute('aria-expanded', 'false');
    input.removeAttribute('aria-activedescendant');
    selectedIndex = -1;
  }

  function renderDropdown(results, query) {
    hideDropdown();
    if (!results.length || document.activeElement !== input) return;

    const limited = results.slice(0, CONFIG.maxResults);
    const html = limited.map((r, i) => renderResult(r, i)).join('');

    const viewAllHtml = results.length > CONFIG.maxResults
      ? `<a href="dataset_summary.html?q=${encodeURIComponent(query)}" tabindex="-1"
           id="hf-result-${limited.length}" role="option" class="hf-ac-view-all">
           Search the catalog table →
         </a>`
      : '';

    dropdownEl.innerHTML = html + viewAllHtml;
    dropdownEl.style.display = 'block';
    input.setAttribute('aria-expanded', 'true');
  }

  // Update keyboard selection
  function updateSelection(direction) {
    const items = dropdownEl.querySelectorAll('[role="option"]');
    if (!items.length) return;

    if (selectedIndex >= 0 && items[selectedIndex]) {
      items[selectedIndex].classList.remove('hf-ac-selected');
      items[selectedIndex].setAttribute('aria-selected', 'false');
    }

    if (direction === 'down') {
      selectedIndex = selectedIndex < items.length - 1 ? selectedIndex + 1 : 0;
    } else {
      selectedIndex = selectedIndex > 0 ? selectedIndex - 1 : items.length - 1;
    }

    items[selectedIndex].classList.add('hf-ac-selected');
    items[selectedIndex].setAttribute('aria-selected', 'true');
    input.setAttribute('aria-activedescendant', items[selectedIndex].id);
    items[selectedIndex].scrollIntoView({ block: 'nearest' });
  }

  // Perform fuzzy search
  function performSearch(query) {
    if (!fuse || query.length < CONFIG.minChars) {
      renderDropdown([], query);
      return;
    }
    const results = fuse.search(query);
    renderDropdown(results, query);
  }

  const debouncedSearch = debounce(performSearch, CONFIG.debounceMs);

  // Event handlers
  function handleInput(e) {
    const query = (e.target.value || '').trim();
    hideDropdown();
    debouncedSearch(query);
  }

  function handleKeydown(e) {
    if (e.isComposing || dropdownEl.style.display === 'none') return;

    switch (e.key) {
      case 'ArrowDown':
        e.preventDefault();
        updateSelection('down');
        break;
      case 'ArrowUp':
        e.preventDefault();
        updateSelection('up');
        break;
      case 'Enter':
        if (selectedIndex >= 0) {
          e.preventDefault();
          const items = dropdownEl.querySelectorAll('[role="option"]');
          if (items[selectedIndex]) {
            window.location.href = items[selectedIndex].href;
          }
        }
        break;
      case 'Escape':
        e.preventDefault();
        hideDropdown();
        break;
    }
  }

  function handleBlur() {
    setTimeout(() => {
      if (document.activeElement !== input) hideDropdown();
    }, 200);
  }

  function handleFocus(e) {
    const query = (e.target.value || '').trim();
    if (query.length >= CONFIG.minChars && fuse) {
      performSearch(query);
    }
  }

  // Load search index from JSON
  async function loadSearchIndex() {
    try {
      const root = document.documentElement.dataset.content_root || '';
      const response = await fetch(root + '_static/dataset_generated/search_index.json');
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      searchIndex = (await response.json()).filter(item =>
        typeof item.url === 'string' && /^\/api\/dataset\/[\w.-]+\.html$/.test(item.url)
      );

      if (typeof Fuse !== 'undefined') {
        fuse = new Fuse(searchIndex, CONFIG.fuseOptions);
        if (document.activeElement === input) performSearch(input.value.trim());
      } else {
        console.warn('[EEGDash] Fuse.js not loaded');
      }
    } catch (err) {
      console.warn('[EEGDash] Failed to load search index:', err.message);
    }
  }

  // Initialize hero search
  function initHeroSearch() {
    if (typeof document === 'undefined') return;

    input = document.querySelector('.hf-search-input, #hf-search-input');
    if (!input) return;

    // Create dropdown
    dropdownEl = createDropdown(input);

    // Attach event listeners
    input.addEventListener('input', handleInput);
    input.addEventListener('keydown', handleKeydown);
    input.addEventListener('blur', handleBlur);
    input.addEventListener('focus', handleFocus);

    // ARIA attributes
    input.setAttribute('role', 'combobox');
    input.setAttribute('aria-autocomplete', 'list');
    input.setAttribute('aria-controls', dropdownEl.id);
    input.setAttribute('aria-expanded', 'false');

    // Load the search index off the critical path. The JSON can be up
    // to ~220 KB and Fuse's constructor is synchronous over every row,
    // so running it inline adds ~70-100 ms of Total Blocking Time and
    // delays the first interaction with the search box. `requestIdleCallback`
    // (with a `setTimeout` fallback for Safari) schedules the work
    // only once the browser has settled after first paint.
    const scheduleIdle = window.requestIdleCallback
      || function (fn) { return setTimeout(fn, 1); };
    scheduleIdle(loadSearchIndex, { timeout: 2000 });
  }

  // Start initialization
  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', initHeroSearch);
  } else {
    initHeroSearch();
  }
})();
