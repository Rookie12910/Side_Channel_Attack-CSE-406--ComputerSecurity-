/* Find the cache line size by running `getconf -a | grep CACHE` */
const LINESIZE = 64;
/* Find the L3 size by running `getconf -a | grep CACHE` */
const LLCSIZE = 4 * 1024 * 1024;
/* Collect traces for 10 seconds; you can vary this */
const TIME = 10000;
/* Collect traces every 5ms; you can vary this */
const P = 5;

function sweep(P) {
  /*
   * Implement this function to run a sweep of the cache.
   * 1. Allocate a buffer of size LLCSIZE.
   * 2. Read each cache line (read the buffer in steps of LINESIZE).
   * 3. Count the number of times each cache line is read in a time period of P milliseconds.
   * 4. Store the count in an array of size K, where K = TIME / P.
   * 5. Return the array of counts.
   */

  const K = TIME / P;
  const counts = [];
  const buffer = new Uint8Array(LLCSIZE);

  // Outer loop for the total duration of the measurement
  for (let i = 0; i < K; i++) {
    let sweep_count = 0;
    const start = performance.now();

    // Inner loop runs for P milliseconds
    while (performance.now() - start < P) {
      // A single sweep: access each cache line in the buffer
      for (let j = 0; j < LLCSIZE; j += LINESIZE) {
        let temp = buffer[j];
      }
      sweep_count++;
    }
    counts.push(sweep_count);
  }
  return counts;
}

self.addEventListener("message", function (e) {
  // Call the sweep function with parameter P and return the result
  if (e.data === "start") {
    const trace = sweep(P);
    self.postMessage(trace);
  }
});
