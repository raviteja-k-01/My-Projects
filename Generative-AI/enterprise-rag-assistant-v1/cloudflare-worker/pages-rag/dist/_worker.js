export default {
  async fetch(request, env) {
    return env.RAG_SERVICE.fetch(request);
  }
};
