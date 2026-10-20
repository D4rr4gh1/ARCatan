PLAN for vision and detection:

- Dice:
  - Tray Detection, find and track tray region
  - Create a bounding box around the tray region
  - Detect dice within the tray region
  - Confirm dice values over stable frames
- Board:
  - Detect board region
  - Create a bounding box around the board region
  - Within the board region, on start detect and record initial hex resources and numbers
  - Track changes to the board state over frames
  - Detect and track player pieces on the board
  - Confirm player piece positions over stable frames
  - Detect and track robber position on the board
  - Confirm robber position over stable frames
- Table:
  - Table region is anything else outside the tray and board regions
  - Track dev cards
  - Track player VPs and positions on the table
- Game Flow:
  - Detect and track dice rolls
  - Confirm dice roll results over stable frames
  - Update board state based on dice rolls and player actions

PLAN for projection:

- There will be a physical board, so for the most part, we will be lighting it appropriately and projecting additional information onto it as needed.
- Projection will be used to highlight game elements, display additional game information, and provide visual feedback to players.
- Projection will be synchronized with the detected game state to ensure accurate overlays.
- Some examples:
  - Displaying the result of a dice roll on the board
  - After a roll, highlight the corresponding hexes on the board
  - Add a visual indicator for players who have gained resources due to a roll
  - Highlighting the robber's position
  - Visual effect for each number rolled before highlighting the hexes
  - Effect for when the robber is moved
  - Effect for when the robber blocks a resource gain
  - Effect for when a player plays a knight
  - Effect for when a player builds a settlement
  - Effect for when a player builds a city
  - Effect for when a player builds a road

Extra Info:

- During setup the system will detect and record the initial board state, including hex resources, numbers, and player pieces.
- This information will be sent to a webapp where the user can make adjustments and confirm the initial board state before the game begins.
- During this setup on the webapp, the user will be able to:
  - Verify the detected hex resources and numbers
  - Adjust any incorrect detections
  - Confirm the initial placement of player pieces
  - Ensure the board state is accurate before starting the game
- They will also be able to:
  - Set where on the board/table each player is sitting, their name and their color - This will allow the programme to correctly associate
    resources and game pieces (settlements, cities, roads, and development cards) with the respective players during the game. It will also be necessary for showing each players VPs
