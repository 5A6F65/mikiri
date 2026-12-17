// Load the engine's own configuration before the WebAssembly module starts.
Module['preRun'] = [() => {
  addRunDependency('mikiri.json');
  fetch(new URL('mikiri.json', import.meta.url))
    .then(response => {
      if (!response.ok) throw new Error('mikiri: cannot load mikiri.json');
      return response.text();
    })
    .then(text => {
      FS.writeFile('/mikiri.json', text);
      removeRunDependency('mikiri.json');
    })
    .catch(abort);
}];
