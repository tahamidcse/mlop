
#include <bits/stdc++.h>
using namespace std;

using ll = long long;

const int MAXB = 320;

int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);

    int n;
    cin >> n;

    vector<ll> a(n + 1), pref(n + 1, 0);

    for (int i = 1; i <= n; i++) {
        cin >> a[i];
        pref[i] = pref[i - 1] + a[i];
    }

    int q;
    cin >> q;

    int B = min(MAXB, (int)sqrt(n) + 1);

    // SOS-like preprocessing for small K:
    // alt[k][j] stores prefix sums of alternating
    // global blocks of length K.

    vector<vector<ll>> alt(B + 1);

    for (int k = 1; k <= B; k++) {

        int blocks = (n + k - 1) / k;

        alt[k].assign(blocks + 1, 0);

        for (int j = 0; j < blocks; j++) {

            int l = j * k + 1;
            int r = min(n, (j + 1) * k);

            ll sum = pref[r] - pref[l - 1];

            if (j % 2 == 0)
                alt[k][j + 1] =
                    alt[k][j] + sum;
            else
                alt[k][j + 1] =
                    alt[k][j] - sum;
        }
    }

    while (q--) {

        int L, R, K;
        cin >> L >> R >> K;

        ll ans = 0;

        if (K <= B) {

            // Number of K-sized groups.
            int groups = (R - L + 1) / K;

            // Starting global block and offset.
            int block = (L - 1) / K;
            int rem = (L - 1) % K;

            // First partial block: positive.
            int firstLen = K - rem;

            ans += pref[L + firstLen - 1]
                 - pref[L - 1];

            // Complete blocks between the edges.
            int startBlock = block + 1;
            int endBlock = block + groups;

            ll middle =
                alt[K][endBlock] -
                alt[K][startBlock];

            // Adjust signs according to starting block.
            if (block % 2 == 1)
                middle = -middle;

            ans += middle;

            // Last partial block.
            int tailLen = rem;

            if (tailLen > 0) {

                int tailL = (block + groups) * K + 1;
                int tailR = tailL + tailLen - 1;

                ll tail = pref[tailR] - pref[tailL - 1];

                if (groups % 2 == 1)
                    tail = -tail;

                ans += tail;
            }

        }
        else {

            // Large K: process groups directly.
            int pos = L;
            int sign = 1;

            while (pos <= R) {

                int end = min(R, pos + K - 1);

                ll sum = pref[end] - pref[pos - 1];

                ans += sign * sum;

                sign *= -1;

                pos = end + 1;
            }
        }

        cout << ans << '\n';
    }

    return 0;
}
