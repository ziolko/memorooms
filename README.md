# Memorooms

Memorooms is a free tool to create 3D view of the places that are close to your heart. It is meant for places you might
not be able to visit again in a few years, like a childhood bedroom, a flat you are moving out of,
or your grandparents' kitchen.

You can build the app from this repository, but the best way to get started is to download the app on iPhone
and Mac from the [App Store](https://apps.apple.com/us/app/memorooms/id6832334198).

The official version is usually a few weeks behind the source code. To use the latest features, 
sign up for the beta version with TestFlight: https://testflight.apple.com/join/s7Kb3QB4.

## How it works

1. Install the app on iPhone **and** Mac (available on App Store).
1. Open Memorooms on iPhone and record a video of the room.
1. Open Memorooms on Mac to load the video from iPhone and start processing it.
1. A fast Mac needs somewhere between ten minutes and an hour to process the video of one room. A slower one takes
   longer.
1. You can now walk around in the room on your computer.

Everything happens locally on your devices, and it's free. Your videos never leave them. The result is a Gaussian splat
in the SOG format (PlayCanvas), so you can back it up and open it in other splat viewers too.

To show a memory to others, the Mac app can:

- **share it as a file**: one web page (.html) with the memory inside, which opens in any browser, also offline - keep
  it,
  send it, or put it on your own website;
- **share it with a link**: `memorooms.app/<id>`, works in any browser for up to 7 days (needs Sign in with Apple; only
  the
  finished memory is uploaded, never the videos).

You need a Mac with Apple silicon, ideally with 16 GB of memory or more.

## Building from source

- Mac app: [mac/README.md](mac/README.md) (Swift Package Manager; `mac/make_app.sh` builds Memorooms.app).
- iPhone app: `ios/` (Xcode project generated with xcodegen from `ios/project.yml`).
- Formats and the iPhone-to-Mac protocol shared by both apps: `shared/`.
- Website and sharing service (Cloudflare Workers, D1, R2): [server/README.md](server/README.md).

## Status of this project

This is something I've built mostly for myself. I am sharing it because the result is really nice,
and I wish someone created it 10 years ago. The results are not perfect, but I will work to improve them further.

## Contributing

Memorooms is developed by its author with the help of AI. Ideas, questions, and feedback are
welcome: please star the repository and join our [Discord](https://discord.gg/a78rTbx2T).

The best way to support this project financially is to use my paid products: 
[Roombelt](https://roombelt.com) and [Naboro](https://naboro.io).

## AI disclaimer

I created Memorooms using Claude Code & [HeyDeer](https://heydeer.ai) (that I work on) for code reviews.
Without AI, the project will simply not exist.

## License

Copyright 2026 ROOMBELT Mateusz Zieliński.

Memorooms is free software: you can redistribute it and/or modify it under the terms of the [GNU Affero General Public
License, version 3](LICENSE), as published by the Free Software Foundation. It is distributed in the hope that it will
be
useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR
PURPOSE.

The name "Memorooms" and its logo and app icon are not covered by the license: please use a different name and icon for
forks and other versions.

Parts of the camera tracking are ports of COLMAP (BSD 3-Clause) and VLFeat (BSD 2-Clause). Third-party credits:
[NOTICE](NOTICE).

The depth model is not part of this repository and has its own license: the app downloads Depth Anything 3
(DA3-LARGE-1.1), whose weights are under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). With this model
Memorooms may be used for non-commercial purposes only.
