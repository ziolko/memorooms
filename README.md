# Memorooms

Memorooms is a free tool to create 3D view of the places that are close to your heart. It is meant for places you might 
not be able to visit again in a few years, like a childhood bedroom, a flat you are moving out of, 
or your grandparents' kitchen.

You can build the app from this repository, but the best way to get started is to download the app on iPhone 
and Mac from the [App Store](https://apps.apple.com/us/app/memorooms/id6832334198).  

## How it works

1. Install the app on iPhone **and** Mac (available on App Store).
1. Open Memorooms on iPhone and record a video of the room.
1. Open Memorooms on Mac to load the video from iPhone and start processing it. 
1. A fast Mac needs somewhere between ten minutes and an hour to process the video of one room. A slower one takes longer.
1. You can now walk around in the room on your computer.

Everything happens locally, and it's free. It doesn't send your videos anywhere. The result is a 
standard .ply file so you can backup it and open in any splat viewer. 

You need a Mac with Apple silicon, ideally with 16 GB of memory or more.

## Status of this project
This is something I've built mostly for myself. I am sharing it because the result is really nice,
and I wish someone created it 10 years ago. This is not meant to be a commercial product. 
The results are not perfect, but I will work to improve them further.

## AI disclaimer

I created Memorooms using Claude Code. Without AI, the project will simply not exist. 

## Contributing

Memorooms is developed by its author alone. Pull requests will not be merged.
Issues and handled only by the author. This is mostly to avoid dealing with reviewing 
low-quality PR's created by AI.

Ideas, questions, and feedback are welcome: please star the repository and join our [Discord](https://discord.gg/a78rTbx2T).

## License

Copyright (C) 2026 Mateusz Zielinski

Memorooms is free software: you can redistribute it and/or modify it under the terms of the GNU Affero General Public License,
version 3, as published by the Free Software Foundation. It is distributed in the hope that it will be useful, but WITHOUT ANY
WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See [LICENSE](LICENSE) for the
full text.

Parts of the camera tracking are ports of COLMAP (BSD 3-Clause) and VLFeat (BSD 2-Clause), and the depth model is Depth Anything 3
(Apache 2.0); their notices are in the Mac app under Help › Licenses (`mac/Sources/Memorooms/App/Licenses.swift`).
