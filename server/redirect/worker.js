// Every request to memorooms.com (www too): 301 to the same path and query on memorooms.app.
export default {
  fetch(request) {
    const url = new URL(request.url);
    return Response.redirect(`https://memorooms.app${url.pathname}${url.search}`, 301);
  },
};
