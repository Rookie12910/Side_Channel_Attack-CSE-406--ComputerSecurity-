/* Find the cache line size by running `getconf -a | grep CACHE` */
const LINESIZE = 64;

function readNlines(n) {
  /*
   * Implement this function to read n cache lines.
   * 1. Allocate a buffer of size n * LINESIZE.
   * 2. Read each cache line (read the buffer in steps of LINESIZE) 10 times.
   * 3. Collect total time taken in an array using `performance.now()`.
   * 4. Return the median of the time taken in milliseconds.
   */
    const bufferSize = n * LINESIZE;
    const buffer = new Uint8Array(bufferSize);
    const times = [];
    const NUM_READS = 10;

    for (let i = 0; i < NUM_READS; i++) {
      const start = performance.now();
      for (let j = 0; j < n; j++) {
        // Accessing a byte in each cache line
        const index = j * LINESIZE;
        // The following line performs the read operation
        let temp = buffer[index]; 
      }
      const end = performance.now();
      times.push(end - start);
    }

    times.sort((a, b) => a - b);
    const median = times[Math.floor(NUM_READS / 2)];
    return median;
  }

self.addEventListener("message", function (e) {
  if (e.data === "start") {
    const results = {};

    /* Call the readNlines function for n = 1, 10, ... 10,000,000 and store the result */
    for (let n = 1; n <= 10000000; n *= 10) {
      try {
        const time = readNlines(n);
        results[n] = time;
      } catch (error) {
        console.error(`Failed at n=${n}:`, error);
        break;
      }
    }


    self.postMessage(results);
  }
});
