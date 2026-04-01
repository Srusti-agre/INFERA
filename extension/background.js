const SCRAPER_BASE = 'https://socialmediadeatils.onrender.com';

chrome.runtime.onMessage.addListener((request, sender, sendResponse) => {
  if (request.action === 'fetchUserDetails') {
    const { platform, username } = request;
    const url = `${SCRAPER_BASE}/${platform}/${username}`;

    fetch(url)
      .then(res => {
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        return res.json();
      })
      .then(data => sendResponse({ success: true, data }))
      .catch(err => sendResponse({ success: false, error: err.message }));

    return true; // async response
  }
});
