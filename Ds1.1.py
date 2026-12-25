

#include <bits/stdc++.h>
using namespace std;

const int B = 20;
const int MAXN = (1 << B);

int freq[MAXN];
int dp[MAXN];

void buildSOS() {
    for (int mask = 0; mask < MAXN; mask++) {
        dp[mask] = freq[mask];
    }

    for (int bit = 0; bit < B; bit++) {
        for (int mask = 0; mask < MAXN; mask++) {
            if (mask & (1 << bit)) {
                dp[mask] += dp[mask ^ (1 << bit)];
            }
        }
    }
}

// Add or delete an element dynamically.
void update(int x, int delta) {

    freq[x] += delta;

    // Enumerate all supersets of x.
    int remaining = (MAXN - 1) ^ x;

    int sub = remaining;

    while (true) {
        int mask = x | sub;

        dp[mask] += delta;

        if (sub == 0) break;

        sub = (sub - 1) & remaining;
    }
}

// Count A such that (X & A) == A.
int query(int x) {
    return dp[x];
}

int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);

    int n;
    cin >> n;

    for (int i = 0; i < n; i++) {
        int x;
        cin >> x;
        freq[x]++;
    }

    // Initial SOS DP.
    buildSOS();

    int q;
    cin >> q;

    while (q--) {
        int type, x;
        cin >> type >> x;

        if (type == 1) {
            // Insert X.
            update(x, +1);
        }
        else if (type == 2) {
            // Delete X.
            if (freq[x] > 0) {
                update(x, -1);
            }
        }
        else if (type == 3) {
            // Count valid elements.
            cout << query(x) << '\n';
        }
    }

    return 0;
}
