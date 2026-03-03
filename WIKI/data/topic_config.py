TOPIC_CONFIG = {
    # ==================================================
    # Cluster 1: Cosmos & Astronomy (우주/천문)
    # *전략: "Star" 같은 단순 단어 제거 -> "Stellar evolution" 등 복합어 사용
    # ==================================================
    0: {"name": "Stellar_Evolution", "keywords": ["Stellar evolution", "Main sequence star", "Red giant branch", "Type Ia supernova", "Neutron star", "White dwarf", "Stellar nursery", "Hertzsprung–Russell diagram", "Stellar nucleosynthesis", "Black dwarf"]},
    1: {"name": "Planetary_Science", "keywords": ["Planetary science", "Gas giant", "Terrestrial planet", "Planetary habitability", "Protoplanetary disk", "Exoplanetary system", "Rogue planet", "Planetary core", "Jovian atmosphere", "Planetary magnetosphere"]},
    2: {"name": "Solar_System", "keywords": ["Solar System", "Kuiper belt object", "Oort cloud", "Asteroid belt", "Trans-Neptunian object", "Short-period comet", "Dwarf planet", "Heliosphere", "Solar wind", "Interplanetary medium"]},
    3: {"name": "Galactic_Astronomy", "keywords": ["Milky Way Galaxy", "Andromeda Galaxy", "Spiral galaxy", "Elliptical galaxy", "Active galactic nucleus", "Local Group", "Galactic bulge", "Dark matter halo", "Interstellar medium", "Star cluster"]},
    4: {"name": "Lunar_Science", "keywords": ["Geology of the Moon", "Lunar maria", "Far side of the Moon", "Lunar impact crater", "Lunar phase", "Regolith", "Tidal locking", "Giant-impact hypothesis", "Lunar water", "Selenography"]},
    5: {"name": "Cosmology", "keywords": ["Big Bang theory", "Cosmic microwave background", "Dark energy", "Cold dark matter", "Expansion of the universe", "Cosmological redshift", "Lambda-CDM model", "Inflationary epoch", "Hubble's law", "Cosmic inflation"]},
    6: {"name": "Black_Hole_Physics", "keywords": ["Stellar black hole", "Event horizon", "Schwarzschild radius", "Supermassive black hole", "Accretion disk", "Spaghettification", "Hawking radiation", "Gravitational singularity", "Quasar", "Sagittarius A*"]},
    7: {"name": "Space_Exploration", "keywords": ["Space exploration", "Apollo program", "Artemis program", "Voyager program", "Mars rover", "Space probe", "Moon landing", "Deep space network", "Space race", "Interplanetary spaceflight"]},
    8: {"name": "Spacecraft_Engineering", "keywords": ["Spacecraft design", "Rocket propulsion", "Atmospheric entry", "Orbital maneuver", "Reaction control system", "Photovoltaic array", "Ion thruster", "Payload fairing", "Reusable launch system", "Space capsule"]},
    9: {"name": "Observational_Astronomy", "keywords": ["Optical telescope", "Hubble Space Telescope", "James Webb Space Telescope", "Radio astronomy", "Observatory", "Adaptive optics", "Astronomical interferometry", "Astronomical spectroscopy", "Reflecting telescope", "Very Large Telescope"]},
    10: {"name": "Astronautics", "keywords": ["Astronaut training", "Extravehicular activity", "Space suit", "Microgravity environment", "Weightlessness", "Space adaptation syndrome", "Human spaceflight", "ISS expedition", "Soyuz spacecraft", "Orbital station"]},
    11: {"name": "Rocketry", "keywords": ["Rocket engine", "Launch vehicle", "Liquid-propellant rocket", "Solid-fuel rocket", "Saturn V", "Falcon 9", "Specific impulse", "Delta-v budget", "Multistage rocket", "Rocket nozzle"]},
    12: {"name": "Space_Habitats", "keywords": ["Space station", "International Space Station", "Mir space station", "Tiangong space station", "Skylab", "Low Earth orbit", "Spacecraft docking", "Space habitat", "Pressurized module", "Life support system"]},
    13: {"name": "Small_Solar_System_Bodies", "keywords": ["Near-Earth object", "Meteoroid", "Meteorite fall", "Comet tail", "Chicxulub impactor", "Impact event", "Ceres (dwarf planet)", "Vesta (asteroid)", "Asteroid mining", "Kuiper belt"]},
    14: {"name": "Exoplanetology", "keywords": ["Exoplanet detection", "Kepler space telescope", "Transit method", "Radial velocity method", "Hot Jupiter", "Super-Earth", "Circumstellar habitable zone", "Goldilocks zone", "Proxima Centauri b", "Planetary migration"]},
    15: {"name": "Constellations", "keywords": ["88 modern constellations", "Zodiac", "Ursa Major", "Orion's Belt", "Cassiopeia", "Celestial sphere", "Star chart", "Asterism", "Right ascension", "Declination"]},
    16: {"name": "Space_Agencies", "keywords": ["NASA", "European Space Agency", "Roscosmos", "JAXA", "Indian Space Research Organisation", "SpaceX", "China National Space Administration", "Blue Origin", "Kennedy Space Center", "Spaceport"]},
    17: {"name": "Eclipses", "keywords": ["Solar eclipse", "Lunar eclipse", "Umbra and penumbra", "Syzygy (astronomy)", "Totality", "Occultation", "Saros cycle", "Transit of Venus", "Solar corona", "Diamond ring effect"]},
    18: {"name": "High_Energy_Astrophysics", "keywords": ["Astrophysics", "General relativity", "Gravitational wave", "Neutrino astronomy", "Gamma-ray burst", "Cosmic ray", "Plasma physics", "Standard Model", "Quantum gravity", "Speed of light"]},
    19: {"name": "Astrobiology", "keywords": ["Search for Extraterrestrial Intelligence", "Drake equation", "Fermi paradox", "Biosignature", "Extremophile", "Panspermia", "Planetary habitability", "Europa (moon)", "Exobiology", "Origin of life"]},

    # ==================================================
    # Cluster 2: Earth & Geography (지구/지리)
    # *전략: "Mountain" -> "Mountain range", "Orology". 지형학적 프로세스 중심.
    # ==================================================
    20: {"name": "Orology", "keywords": ["Mountain range", "Summit", "Mount Everest", "Himalayas", "Andes", "Tibetan Plateau", "Mountaineering", "Topographic prominence", "Alpine climate", "Fold mountains"]},
    21: {"name": "Volcanology", "keywords": ["Volcanic eruption", "Magma chamber", "Lava flow", "Stratovolcano", "Shield volcano", "Caldera", "Ring of Fire", "Supervolcano", "Pyroclastic flow", "Volcanic ash"]},
    22: {"name": "Oceanography", "keywords": ["Pacific Ocean", "Atlantic Ocean", "Ocean current", "Mariana Trench", "Coral reef ecosystem", "Sea level rise", "Ocean tides", "Marine biology", "Thermohaline circulation", "Abyssal zone"]},
    23: {"name": "Fluvial_Geography", "keywords": ["Amazon River", "Nile River", "River delta", "Drainage basin", "Floodplain", "Estuary", "Tributary", "Meander", "Oxbow lake", "River discharge"]},
    24: {"name": "Limnology", "keywords": ["Freshwater lake", "Great Lakes", "Caspian Sea", "Water reservoir", "Limnology", "Pond ecosystem", "Dead Sea", "Glacial lake", "Eutrophication", "Salt lake"]},
    25: {"name": "Arid_Land_Geomorphology", "keywords": ["Sahara Desert", "Gobi Desert", "Sand dune", "Oasis", "Arid climate", "Desertification", "Xerophyte", "Aeolian processes", "Rain shadow", "Dryland"]},
    26: {"name": "Forest_Ecology", "keywords": ["Tropical rainforest", "Amazon rainforest", "Deforestation", "Taiga biome", "Deciduous forest", "Forest canopy", "Old-growth forest", "Jungle", "Biodiversity hotspot", "Temperate broadleaf forest"]},
    27: {"name": "Insular_Geography", "keywords": ["Archipelago", "Atoll", "Greenland", "Madagascar", "Hawaiian Islands", "Peninsula", "Barrier reef", "Islet", "Island endemism", "Volcanic island"]},
    28: {"name": "Glaciology", "keywords": ["Antarctic ice sheet", "Arctic Ocean", "Glacier calving", "Iceberg", "Sea ice", "North Pole", "South Pole", "Tundra biome", "Permafrost", "Ice sheet"]},
    29: {"name": "Climatology", "keywords": ["Anthropogenic climate change", "Global warming", "Greenhouse gas emissions", "Carbon dioxide levels", "Paris Agreement", "Paleoclimatology", "Carbon footprint", "Sea level rise", "IPCC report", "Climate model"]},
    30: {"name": "Meteorology", "keywords": ["Weather forecasting", "Cumulonimbus cloud", "Precipitation", "Severe thunderstorm", "Tornado genesis", "Atmospheric pressure", "Relative humidity", "Frontal system", "Doppler radar", "Barometer"]},
    31: {"name": "Seismology", "keywords": ["Earthquake magnitude", "Plate tectonics", "San Andreas Fault", "Richter scale", "Tsunami generation", "Epicenter", "Seismic wave", "Fault line", "Subduction zone", "Seismograph"]},
    32: {"name": "Tropical_Cyclones", "keywords": ["Tropical cyclone", "Hurricane season", "Typhoon", "Storm surge", "Eye of the storm", "Cyclogenesis", "Asian Monsoon", "Saffir–Simpson scale", "Wind shear", "Landfall"]},
    33: {"name": "Speleology", "keywords": ["Cave system", "Speleology", "Stalactite and stalagmite", "Karst topography", "Limestone cave", "Cavern", "Spelunking", "Lava tube", "Subterranean river", "Speleothem"]},
    34: {"name": "Urban_Geography", "keywords": ["Urbanization", "Metropolitan area", "Skyscraper", "Urban planning", "Central business district", "Suburbs", "Urban infrastructure", "Megacity", "Zoning laws", "Gentrification"]},
    35: {"name": "Conservation_Areas", "keywords": ["National park service", "Yellowstone National Park", "Nature reserve", "Wildlife conservation", "Yosemite", "Protected area", "Park ranger", "UNESCO World Heritage Site", "Ecotourism", "Biosphere reserve"]},
    36: {"name": "Geology", "keywords": ["Plate tectonics", "Igneous rock", "Sedimentary rock", "Metamorphic rock", "Lithosphere", "Fossil record", "Geological time scale", "Mineralogy", "Continental crust", "Stratigraphy"]},
    37: {"name": "Cartography", "keywords": ["Map projection", "Cartography", "Geographic coordinate system", "Latitude and longitude", "Global Positioning System", "World atlas", "Topographic map", "Mercator projection", "Geodesy", "Navigation"]},
    38: {"name": "Political_Geography", "keywords": ["Sovereign state", "National border", "Nation-state", "Geopolitics", "Diplomatic recognition", "International relations", "Territorial dispute", "Capital city", "United Nations member states", "Political map"]},
    39: {"name": "Continental_Geography", "keywords": ["Eurasia", "Subcontinent", "North America", "South America", "Oceania", "Antarctica", "Pangaea", "Continental drift", "Supercontinent", "Plate tectonics"]},

    # ==================================================
    # Cluster 3: Zoology (동물학)
    # *전략: "Dogs" -> "Canidae", "Domestic dog". 생물학적 분류명 사용.
    # ==================================================
    40: {"name": "Mammalogy", "keywords": ["Mammalia", "Marsupial", "Placental mammal", "Primate", "Rodentia", "Chiroptera", "Cetacean", "Proboscidea", "Mammary gland", "Warm-blooded"]},
    41: {"name": "Ornithology", "keywords": ["Aves", "Bird of prey", "Penguin", "Strigiformes", "Psittaciformes", "Bird migration", "Ornithology", "Passerine", "Plumage", "Avian anatomy"]},
    42: {"name": "Herpetology_Reptiles", "keywords": ["Reptilia", "Squamata", "Testudines", "Crocodilia", "Dinosauria", "Ectotherm", "Snake scales", "Venomous snake", "Chameleon", "Amniote"]},
    43: {"name": "Herpetology_Amphibians", "keywords": ["Amphibia", "Anura", "Salamander", "Newt", "Metamorphosis", "Tadpole", "Wetland habitat", "Caecilian", "Cutaneous respiration", "Amphibian decline"]},
    44: {"name": "Ichthyology", "keywords": ["Actinopterygii", "Chondrichthyes", "Shark anatomy", "Salmonidae", "Tuna", "Batoidea", "Fish gill", "Coral reef fish", "Ichthyology", "Swim bladder"]},
    45: {"name": "Entomology", "keywords": ["Insecta", "Lepidoptera", "Hymenoptera", "Formicidae", "Coleoptera", "Diptera", "Complete metamorphosis", "Exoskeleton", "Pollinator", "Larval stage"]},
    46: {"name": "Arachnology", "keywords": ["Arachnida", "Araneae", "Scorpion", "Ixodida", "Mite", "Spider web", "Spider venom", "Tarantula", "Chelicerae", "Arachnology"]},
    47: {"name": "Marine_Biology", "keywords": ["Marine biology", "Cetacea", "Delphinidae", "Cephalopod", "Teuthida", "Cnidaria", "Crustacean", "Marine plankton", "Coral reef ecosystem", "Deep-sea fish"]},
    48: {"name": "Paleontology_Dinosaurs", "keywords": ["Dinosauria", "Tyrannosaurus rex", "Triceratops", "Velociraptor", "Jurassic period", "Cretaceous period", "Fossil excavation", "Mass extinction event", "Paleontology", "Pterosaur"]},
    49: {"name": "Cynology", "keywords": ["Canis lupus familiaris", "Dog breed", "Gray wolf", "Golden Retriever", "German Shepherd", "Domestication of the dog", "Canidae", "Working dog", "Kennel club", "Dog behavior"]},
    50: {"name": "Felinology", "keywords": ["Felis catus", "Domestic cat", "Panthera leo", "Panthera tigris", "Leopard", "Cheetah", "Jaguar", "Felidae", "Big cat", "Purring"]},
    51: {"name": "Animal_Husbandry", "keywords": ["Livestock farming", "Cattle", "Domestic pig", "Sheep farming", "Poultry farming", "Goat", "Dairy farming", "Animal husbandry", "Domestication", "Pasture"]},
    52: {"name": "Apex_Predators", "keywords": ["Apex predator", "Carnivora", "Pack hunting", "Predation", "Food web", "Gray wolf", "Ambush predator", "Scavenger", "Spotted hyena", "Ursidae"]},
    53: {"name": "Primatology", "keywords": ["Primate", "Hominidae", "Chimpanzee", "Gorilla", "Orangutan", "Old World monkey", "Lemur", "Great ape", "Human evolution", "Primate intelligence"]},
    54: {"name": "Rodentology", "keywords": ["Rodentia", "Muridae", "Brown rat", "Squirrel", "Beaver dam", "Hamster", "Capybara", "Guinea pig", "Incisor", "Rodent control"]},
    55: {"name": "Cetology", "keywords": ["Cetacea", "Balaenoptera musculus", "Killer whale", "Humpback whale", "Bottlenose dolphin", "Porpoise", "Animal echolocation", "Blowhole", "Marine mammal", "Blubber"]},
    56: {"name": "Marsupial_Biology", "keywords": ["Marsupial", "Macropodidae", "Koala", "Vombatidae", "Tasmanian devil", "Didelphimorphia", "Marsupium", "Australian fauna", "Wallaby", "Eucalyptus"]},
    57: {"name": "Ursology", "keywords": ["Ursidae", "Polar bear", "Grizzly bear", "Giant panda", "American black bear", "Hibernation", "Omnivore", "Bear cub", "Bear claw", "Kodiak bear"]},
    58: {"name": "Conservation_Biology", "keywords": ["Endangered species", "Holocene extinction", "Conservation status", "IUCN Red List", "Poaching", "Habitat destruction", "Wildlife conservation", "Rhinoceros", "Ivory trade", "Giant panda"]},
    59: {"name": "Ethology", "keywords": ["Ethology", "Instinct", "Mating system", "Bird migration", "Social behavior", "Crypsis", "Hibernation", "Animal communication", "Territory (animal)", "Pack hunter"]},

    # ==================================================
    # Cluster 4: Botany & Mycology (식물/균류)
    # *전략: "Flowers" -> "Angiosperms", "Inflorescence". "Vegetables" -> "Root vegetables".
    # ==================================================
    60: {"name": "Dendrology", "keywords": ["Tree biology", "Forest ecology", "Quercus", "Pinus", "Acer (plant)", "Wood anatomy", "Tree bark", "Deciduous", "Tree trunk", "Conifer"]},
    61: {"name": "Floriculture", "keywords": ["Flowering plant", "Rosa (plant)", "Orchidaceae", "Tulipa", "Pollination syndrome", "Floral nectar", "Petal", "Flower garden", "Floral design", "Helianthus"]},
    62: {"name": "Pomology", "keywords": ["Edible fruit", "Malus domestica", "Banana", "Citrus fruit", "Viticulture", "Berry", "Orchard", "Seed dispersal", "Fruit anatomy", "Vitamin C"]},
    63: {"name": "Olericulture", "keywords": ["Vegetable growing", "Solanum tuberosum", "Tomato", "Daucus carota", "Allium cepa", "Lettuce", "Crop rotation", "Root vegetable", "Plant nutrition", "Cruciferous vegetables"]},
    64: {"name": "Cereal_Science", "keywords": ["Cereal grain", "Wheat farming", "Oryza sativa", "Maize", "Barley", "Oat", "Grain processing", "Flour milling", "Staple food", "Gluten"]},
    65: {"name": "Mycology", "keywords": ["Fungus", "Edible mushroom", "Yeast", "Mold", "Penicillin", "Mycelium", "Spore dispersal", "Truffle", "Lichen", "Decomposition"]},
    66: {"name": "Herbalism", "keywords": ["Medicinal plants", "Culinary herb", "Ocimum basilicum", "Mentha", "Rosmarinus", "Traditional medicine", "Essential oil", "Herbal tea", "Aromatherapy", "Allium sativum"]},
    67: {"name": "Agrostology", "keywords": ["Poaceae", "Bamboo", "Lawn", "Pasture", "Prairie", "Savanna", "Sugarcane", "Meadow", "Turfgrass", "Forage"]},
    68: {"name": "Plant_Physiology", "keywords": ["Plant botany", "Photosynthesis", "Chlorophyll", "Plant cell", "Root system", "Plant stem", "Leaf morphology", "Flowering plant", "Pollination", "Seed germination"]},
    69: {"name": "Agronomy", "keywords": ["Agronomy", "Arable farming", "Cash crop", "Irrigation system", "Fertilizer", "Pesticide", "Harvest", "Soil science", "Sustainable agriculture", "Organic farming"]},
    70: {"name": "Silviculture", "keywords": ["Silviculture", "Logging", "Lumber", "Deforestation", "Reforestation", "Wood product", "Pulp and paper industry", "Forest management", "Timber industry", "Afforestation"]},
    71: {"name": "Horticulture", "keywords": ["Horticulture", "Landscape architecture", "Garden design", "Greenhouse", "Lawn care", "Plant propagation", "Bonsai", "Botanical garden", "Pruning", "Arboriculture"]},
    72: {"name": "Tropical_Botany", "keywords": ["Tropical rainforest", "Arecaceae", "Coconut", "Banana", "Orchidaceae", "Jungle vegetation", "Cocoa bean", "Coffee production", "Hevea brasiliensis", "Epiphyte"]},
    73: {"name": "Xerophytes", "keywords": ["Cactaceae", "Succulent plant", "Aloe vera", "Desert flora", "Drought tolerance", "Agave", "Opuntia", "Plant spine", "Saguaro", "Xerophyte"]},
    74: {"name": "Spermatophyta", "keywords": ["Seed", "Germination", "Edible nut", "Cereal germ", "Pollen", "Sprouting", "Seedling", "Seed dispersal", "Sunflower seed", "Acorn"]},
    75: {"name": "Plant_Anatomy_Leaves", "keywords": ["Plant leaf", "Foliage", "Photosynthesis", "Autumn leaf color", "Chloroplast", "Needle-leaved tree", "Canopy (biology)", "Stoma", "Frond", "Plant litter"]},
    76: {"name": "Plant_Anatomy_Roots", "keywords": ["Root system", "Rhizome", "Tuber", "Bulb", "Carrot", "Ginger", "Soil nutrient", "Mycorrhiza", "Taproot", "Root hair"]},
    77: {"name": "Weed_Science", "keywords": ["Noxious weed", "Invasive plant species", "Herbicide", "Taraxacum", "Kudzu", "Pest control", "Lawn weed", "Plant competition", "Garden pest", "Weed control"]},
    78: {"name": "Phycology", "keywords": ["Algae", "Seaweed", "Kelp forest", "Phytoplankton", "Cyanobacteria", "Algal bloom", "Aquatic plant", "Biofuel", "Diatom", "Chlorophyta"]},
    79: {"name": "Phytopathology", "keywords": ["Plant pathology", "Potato blight", "Rust (fungus)", "Powdery mildew", "Root rot", "Agricultural pest", "Aphid", "Fungicide", "Plant virus", "Crop failure"]},

    # ==================================================
    # Cluster 5: Medical Science (의학)
    # *전략: "Drugs" -> "Pharmaceutical drug". "Cancer" -> "Oncology", "Carcinoma".
    # ==================================================
    80: {"name": "Medical_Profession", "keywords": ["Physician", "Medical doctor", "Surgeon", "Medical school", "Nursing", "Hospital staff", "Stethoscope", "Hippocratic Oath", "Patient care", "Medical specialty"]},
    81: {"name": "Healthcare_Facilities", "keywords": ["Hospital", "Emergency department", "Intensive care unit", "Surgery center", "Ambulance service", "Health clinic", "Healthcare system", "Nursing home", "Paramedic", "Medical triage"]},
    82: {"name": "General_Surgery", "keywords": ["Surgery", "Surgeon", "General anaesthesia", "Surgical operation", "Organ transplantation", "Plastic surgery", "Surgical suture", "Scalpel", "Appendectomy", "Trauma surgery"]},
    83: {"name": "Pharmacology", "keywords": ["Pharmaceutical drug", "Medication", "Antibiotic", "Vaccine", "Analgesic", "Pharmacy", "Medical prescription", "Pharmacology", "Aspirin", "Penicillin"]},
    84: {"name": "Pathology", "keywords": ["Disease", "Illness", "Medical symptom", "Infection", "Medical diagnosis", "Chronic condition", "Pathology", "Fever", "Pain management", "Medical syndrome"]},
    85: {"name": "Virology", "keywords": ["Virus", "Influenza", "COVID-19", "HIV/AIDS", "Viral vaccine", "Pandemic", "Ebola", "Common cold", "Herd immunity", "Viral replication"]},
    86: {"name": "Bacteriology", "keywords": ["Bacteria", "Antibiotic resistance", "Bacterial infection", "Escherichia coli", "Salmonella", "Tuberculosis", "Microbiology", "Probiotic", "Staphylococcus", "Bacterial pneumonia"]},
    87: {"name": "Oncology", "keywords": ["Cancer", "Tumor", "Chemotherapy", "Radiation therapy", "Leukemia", "Breast cancer", "Lung cancer", "Oncology", "Carcinogen", "Metastasis"]},
    88: {"name": "Cardiology", "keywords": ["Cardiovascular disease", "Myocardial infarction", "Stroke", "Hypertension", "Cardiology", "Cholesterol", "Coronary artery", "Heart failure", "Artificial cardiac pacemaker", "Cardiac arrest"]},
    89: {"name": "Neurology", "keywords": ["Neurology", "Alzheimer's disease", "Parkinson's disease", "Brain stroke", "Epilepsy", "Migraine", "Dementia", "Multiple sclerosis", "Brain tumor", "Concussion"]},
    90: {"name": "Psychiatry", "keywords": ["Mental health", "Major depressive disorder", "Anxiety disorder", "Schizophrenia", "Bipolar disorder", "Psychiatry", "Psychotherapy", "Suicide prevention", "Psychological stress", "PTSD"]},
    91: {"name": "Dentistry", "keywords": ["Dentistry", "Tooth decay", "Dentist", "Dental caries", "Gingiva", "Dental braces", "Root canal treatment", "Oral hygiene", "Toothbrush", "Fluoride"]},
    92: {"name": "Ophthalmology", "keywords": ["Ophthalmology", "Human eye", "Visual impairment", "Blindness", "Corrective lens", "Cataract", "Glaucoma", "LASIK", "Retina", "Contact lens"]},
    93: {"name": "Dermatology", "keywords": ["Dermatology", "Human skin", "Acne vulgaris", "Eczema", "Psoriasis", "Skin cancer", "Sunburn", "Skin rash", "Dermatologist", "Melanoma"]},
    94: {"name": "Pediatrics", "keywords": ["Pediatrics", "Child development", "Infant", "Vaccination schedule", "Childhood", "Baby", "Human growth", "Measles", "Chickenpox", "Pediatrician"]},
    95: {"name": "Nutritional_Science", "keywords": ["Human nutrition", "Healthy diet", "Vitamin", "Obesity", "Protein", "Carbohydrate", "Calorie", "Malnutrition", "Diabetes mellitus", "Healthy eating"]},
    96: {"name": "Immunology", "keywords": ["Immune system", "Antibody", "White blood cell", "Allergy", "Autoimmune disease", "Immunology", "Vaccination", "Inflammation", "Lymph node", "Adaptive immunity"]},
    97: {"name": "Integrative_Medicine", "keywords": ["Alternative medicine", "Acupuncture", "Herbal medicine", "Homeopathy", "Chiropractic", "Yoga", "Meditation", "Placebo effect", "Holistic health", "Traditional Chinese medicine"]},
    98: {"name": "Public_Health", "keywords": ["Public health", "Epidemic", "Global pandemic", "World Health Organization", "Sanitation", "Hygiene", "Health policy", "Quarantine", "Vaccination program", "Epidemiology"]},
    99: {"name": "Obstetrics", "keywords": ["Pregnancy", "Childbirth", "Obstetrics", "Fetus", "Medical ultrasound", "Midwife", "Caesarean section", "Fertility", "Miscarriage", "Prenatal care"]},

    # ==================================================
    # Cluster 6: Human Bio & Psych (인체/심리)
    # *전략: "Memory" -> "Long-term memory". "Sleep" -> "REM sleep". 구체적 생리/심리 현상 명시.
    # ==================================================
    100: {"name": "Human_Anatomy", "keywords": ["Human anatomy", "Human body", "Organ (biology)", "Biological tissue", "Human skeleton", "Muscle tissue", "Nervous system", "Human skin", "Blood", "Human physiology"]},
    101: {"name": "Osteology", "keywords": ["Bone", "Human skeleton", "Skull", "Vertebral column", "Rib cage", "Femur", "Bone fracture", "Joint", "Osteoporosis", "Calcium metabolism"]},
    102: {"name": "Myology", "keywords": ["Muscle", "Physical strength", "Physical exercise", "Tendon", "Bodybuilding", "Protein", "Muscle cramp", "Muscular system", "Biceps", "Cardiac muscle"]},
    103: {"name": "Genetics", "keywords": ["Genetics", "DNA", "Gene", "Chromosome", "Genome", "Mutation", "Heredity", "CRISPR gene editing", "DNA double helix", "Cloning"]},
    104: {"name": "Cell_Biology", "keywords": ["Cell (biology)", "Stem cell", "Mitosis", "Cell nucleus", "Mitochondrion", "Cell membrane", "Prokaryote", "Microscope", "Cell division", "Cell biology"]},
    105: {"name": "Hematology", "keywords": ["Blood", "Red blood cell", "White blood cell", "Hemoglobin", "Blood type", "Bleeding", "Anemia", "Platelet", "Blood plasma", "Blood transfusion"]},
    106: {"name": "Gastroenterology", "keywords": ["Digestion", "Stomach", "Small intestine", "Liver", "Pancreas", "Esophagus", "Colon (anatomy)", "Digestive enzyme", "Gut microbiota", "Metabolism"]},
    107: {"name": "Pulmonology", "keywords": ["Lung", "Breathing", "Respiratory system", "Oxygen", "Asthma", "Pneumonia", "Bronchus", "Carbon dioxide", "Thoracic diaphragm", "Tobacco smoking"]},
    108: {"name": "Neuroscience", "keywords": ["Nervous system", "Human brain", "Spinal cord", "Peripheral nerve", "Neuron", "Synapse", "Reflex", "Pain", "Paralysis", "Neurotransmitter"]},
    109: {"name": "Endocrinology", "keywords": ["Hormone", "Insulin", "Testosterone", "Estrogen", "Thyroid", "Adrenal gland", "Diabetes mellitus", "Puberty", "Endocrine system", "Growth hormone"]},
    110: {"name": "Evolutionary_Biology", "keywords": ["Evolution", "Charles Darwin", "Natural selection", "Fossil", "Common descent", "Adaptation", "Human evolution", "Species", "Survival of the fittest", "Great ape"]},
    111: {"name": "Psychology", "keywords": ["Psychology", "Mind", "Human behavior", "Sigmund Freud", "Psychotherapy", "Mental disorder", "Cognition", "Psychological experiment", "Counseling psychology", "Psychoanalysis"]},
    112: {"name": "Affective_Science", "keywords": ["Emotion", "Happiness", "Sadness", "Anger", "Fear", "Love", "Psychological stress", "Mood (psychology)", "Crying", "Empathy"]},
    113: {"name": "Cognitive_Science", "keywords": ["Cognition", "Thought", "Reasoning", "Human intelligence", "Problem solving", "Decision-making", "Creativity", "Logic", "Human brain", "Intelligence quotient"]},
    114: {"name": "Memory_Studies", "keywords": ["Memory", "Amnesia", "Recall (memory)", "Alzheimer's disease", "Learning", "Short-term memory", "Long-term memory", "Hippocampus", "Forgetting", "Déjà vu"]},
    115: {"name": "Sleep_Science", "keywords": ["Sleep", "Dream", "Insomnia", "Rapid eye movement sleep", "Nap", "Circadian rhythm", "Melatonin", "Nightmare", "Snoring", "Bed"]},
    116: {"name": "Developmental_Psychology", "keywords": ["Child development", "Infant", "Toddler", "Adolescence", "Puberty", "Parenting", "Learning", "Jean Piaget", "Human growth", "Speech acquisition"]},
    117: {"name": "Personality_Psychology", "keywords": ["Personality", "Introversion", "Extroversion", "Moral character", "Temperament", "Myers–Briggs Type Indicator", "Personality trait", "Behavior", "Psychology", "Charisma"]},
    118: {"name": "Consciousness_Studies", "keywords": ["Consciousness", "Awareness", "Mind", "Self-awareness", "Unconscious mind", "Coma", "Perception", "Soul", "Artificial intelligence", "Philosophy of mind"]},
    119: {"name": "Sensory_Systems", "keywords": ["Sense", "Visual perception", "Hearing", "Smell", "Taste", "Somatosensory system", "Human eye", "Ear", "Nose", "Perception"]},

    # ==================================================
    # Cluster 7: Ancient History (고대사)
    # *전략: "War" -> "Ancient warfare". "Rome" -> "Roman Republic".
    # ==================================================
    120: {"name": "Ancient_Egypt", "keywords": ["Ancient Egypt", "Egyptian pyramid", "Pharaoh", "Great Sphinx of Giza", "Mummy", "Cleopatra", "Nile", "Egyptian hieroglyphs", "Tutankhamun", "Giza Necropolis"]},
    121: {"name": "Ancient_Greece", "keywords": ["Ancient Greece", "Classical Athens", "Sparta", "Alexander the Great", "Plato", "Aristotle", "Socrates", "Ancient Olympic Games", "Parthenon", "Athenian democracy"]},
    122: {"name": "Roman_Empire", "keywords": ["Roman Empire", "Ancient Rome", "Julius Caesar", "Augustus", "Gladiator", "Colosseum", "Latin", "Roman legion", "Pompeii", "Roman emperor"]},
    123: {"name": "Mesopotamia", "keywords": ["Mesopotamia", "Sumer", "Babylon", "Tigris", "Euphrates", "Cuneiform", "Code of Hammurabi", "Ziggurat", "Assyria", "Epic of Gilgamesh"]},
    124: {"name": "Ancient_China", "keywords": ["Ancient China", "Great Wall of China", "Qin Shi Huang", "Han dynasty", "Confucius", "Silk Road", "Terracotta Army", "Emperor of China", "Three Kingdoms", "Dynasty"]},
    125: {"name": "Indus_Valley", "keywords": ["Indus Valley Civilisation", "Mohenjo-daro", "Harappa", "History of India", "History of Pakistan", "Bronze Age", "Ancient India", "Vedas", "Sanskrit", "Caste system"]},
    126: {"name": "Pre_Columbian_Civilizations", "keywords": ["Maya civilization", "Aztec Empire", "Inca Empire", "Machu Picchu", "History of Mexico", "History of Peru", "Mesoamerican pyramids", "Tenochtitlan", "Conquistador", "Human sacrifice"]},
    127: {"name": "Prehistory", "keywords": ["Prehistory", "Stone Age", "Cave painting", "Neolithic", "Paleolithic", "Hunter-gatherer", "Control of fire by early humans", "Homo sapiens", "Neanderthal", "Stone tool"]},
    128: {"name": "Archaeology", "keywords": ["Archaeology", "Archaeological excavation", "Fossil", "Ruins", "Cultural artifact", "Mummy", "Radiocarbon dating", "Tomb", "Ancient history", "Civilization"]},
    129: {"name": "Bronze_Age", "keywords": ["Bronze Age", "Bronze", "Trojan War", "Mycenaean Greece", "Hittites", "Ancient Near East", "Chariot", "Bronze Age sword", "Smelting", "Late Bronze Age collapse"]},
    130: {"name": "Iron_Age", "keywords": ["Iron Age", "Iron", "Steel", "Celts", "Blacksmith", "Iron Age sword", "Agriculture", "Fortification", "History", "Metallurgy"]},
    131: {"name": "Viking_Age", "keywords": ["Vikings", "Norse mythology", "Thor", "Odin", "Longship", "Viking raid", "Scandinavia", "Valhalla", "Runes", "Erik the Red"]},
    132: {"name": "Middle_Ages", "keywords": ["Middle Ages", "Medieval period", "Knight", "Castle", "Feudalism", "Crusades", "Black Death", "Monarchy", "Sword", "Chivalry"]},
    133: {"name": "Byzantine_Empire", "keywords": ["Byzantine Empire", "Constantinople", "Istanbul", "Eastern Orthodox Church", "Justinian I", "Hagia Sophia", "Roman Empire", "Greek language", "Roman emperor", "Crusades"]},
    134: {"name": "Ottoman_Empire", "keywords": ["Ottoman Empire", "Sultan", "Istanbul", "History of Turkey", "Janissary", "Suleiman the Magnificent", "Harem", "Islam", "Caliphate", "World War I"]},
    135: {"name": "Mongol_Empire", "keywords": ["Mongol Empire", "Genghis Khan", "Kublai Khan", "Mongol horse", "Mounted archery", "Silk Road", "Mongol invasion", "Khan", "Eurasian Steppe", "Nomad"]},
    136: {"name": "Renaissance", "keywords": ["Renaissance", "Leonardo da Vinci", "Michelangelo", "Art history", "Italy", "Florence", "Renaissance humanism", "Painting", "Sculpture", "Mona Lisa"]},
    137: {"name": "Reformation", "keywords": ["Reformation", "Martin Luther", "Protestantism", "Catholic Church", "Pope", "Christianity", "Bible", "Christian Church", "European wars of religion", "Henry VIII"]},
    138: {"name": "Age_of_Discovery", "keywords": ["Age of Discovery", "Christopher Columbus", "Explorer", "Sailing ship", "Navigation", "New World", "Colonialism", "Spice trade", "Spice", "Cartography"]},
    139: {"name": "Ancient_Warfare", "keywords": ["Ancient warfare", "Battle", "Sword", "Shield", "Body armor", "Chariot", "Siege", "Archer", "Phalanx", "Sparta"]},

    # ==================================================
    # Cluster 8: Modern History & Conflict (현대사)
    # *전략: "Peace" -> "Peace treaty", "Diplomacy". "Terrorism" -> "Counter-terrorism", "Al-Qaeda".
    # ==================================================
    140: {"name": "World_War_I", "keywords": ["World War I", "Trench warfare", "Archduke Franz Ferdinand", "Allied Powers", "Central Powers", "Treaty of Versailles", "Machine gun", "Western Front", "Battle of the Somme", "Chemical warfare"]},
    141: {"name": "World_War_II", "keywords": ["World War II", "Adolf Hitler", "Nazi Germany", "The Holocaust", "Attack on Pearl Harbor", "Normandy landings", "Atomic bombings of Hiroshima and Nagasaki", "Winston Churchill", "Joseph Stalin", "Axis powers"]},
    142: {"name": "Cold_War", "keywords": ["Cold War", "Soviet Union", "United States", "Communism", "Nuclear weapon", "Berlin Wall", "Cuban Missile Crisis", "Space Race", "Espionage", "KGB"]},
    143: {"name": "American_Civil_War", "keywords": ["American Civil War", "Abraham Lincoln", "Slavery in the United States", "Confederate States of America", "Union (American Civil War)", "Battle of Gettysburg", "Robert E. Lee", "Ulysses S. Grant", "Southern United States", "Northern United States"]},
    144: {"name": "Revolutions", "keywords": ["French Revolution", "Russian Revolution", "American Revolution", "Guillotine", "Napoleon", "Vladimir Lenin", "Independence", "Liberty", "Monarchy", "Rebellion"]},
    145: {"name": "Colonialism", "keywords": ["Colonialism", "British Empire", "Imperialism", "Colony", "Independence", "Atlantic slave trade", "Africa", "British Raj", "Decolonization", "Scramble for Africa"]},
    146: {"name": "Vietnam_War", "keywords": ["Vietnam War", "Vietnam", "Viet Cong", "Ho Chi Minh", "United States", "Anti-war movement", "Jungle warfare", "Guerrilla warfare", "Communism", "Fall of Saigon"]},
    147: {"name": "Korean_War", "keywords": ["Korean War", "North Korea", "South Korea", "Kim Il-sung", "Seoul", "38th parallel north", "United Nations", "Douglas MacArthur", "Battle of Inchon", "Korean Demilitarized Zone"]},
    148: {"name": "Terrorism", "keywords": ["Terrorism", "September 11 attacks", "Al-Qaeda", "Islamic State", "Bomb", "Terrorist attack", "Aircraft hijacking", "Taliban", "National security", "Counter-terrorism"]},
    149: {"name": "Military_Science", "keywords": ["Military", "Army", "Navy", "Air force", "Soldier", "General", "War", "Military defense", "Military base", "Military strategy"]},
    150: {"name": "Modern_Weaponry", "keywords": ["Weapon", "Firearm", "Rifle", "Missile", "Tank", "Bomb", "Sword", "Explosive", "Ammunition", "Gun"]},
    151: {"name": "Nuclear_Weapons", "keywords": ["Nuclear weapon", "Atomic bomb", "Hiroshima", "Nagasaki", "Acute radiation syndrome", "Manhattan Project", "Cold War", "Nuclear disarmament", "Thermonuclear weapon", "Nuclear fallout"]},
    152: {"name": "Dictatorships", "keywords": ["Dictator", "Adolf Hitler", "Joseph Stalin", "Benito Mussolini", "Mao Zedong", "Kim Jong Un", "Totalitarianism", "Fascism", "Regime", "Tyrant"]},
    153: {"name": "Peace_Studies", "keywords": ["Peace", "United Nations", "Peace treaty", "Diplomacy", "Nobel Peace Prize", "Pacifism", "Conflict resolution", "Ceasefire", "Mahatma Gandhi", "Nonviolence"]},
    154: {"name": "Civil_Rights_Movement", "keywords": ["Civil rights movement", "Martin Luther King Jr.", "Racial segregation", "Racism", "Social equality", "Protest", "Freedom", "Nelson Mandela", "Apartheid", "Discrimination"]},
    155: {"name": "Space_Race", "keywords": ["Space Race", "Moon landing", "Apollo 11", "Sputnik 1", "NASA", "Soviet space program", "Astronaut", "Neil Armstrong", "Rocket", "Cold War"]},
    156: {"name": "Industrial_Revolution", "keywords": ["Industrial Revolution", "Steam engine", "Factory", "Machine", "Coal", "Rail transport", "Textile", "Urbanization", "Laborer", "Invention"]},
    157: {"name": "Great_Depression", "keywords": ["Great Depression", "Wall Street Crash of 1929", "Unemployment", "Poverty", "Economy", "Franklin D. Roosevelt", "New Deal", "1930s", "Bank", "Recession"]},
    158: {"name": "Digital_Revolution", "keywords": ["Digital Revolution", "Internet", "Computer", "Smartphone", "World Wide Web", "Social media", "Information Age", "Technology", "Google", "Apple Inc."]},
    159: {"name": "Historiography", "keywords": ["History", "Historian", "Past", "Timeline", "Event", "Archive", "Biography", "Document", "Primary source", "Historical era"]},

    # ==================================================
    # Cluster 9: Society & Politics (사회/정치)
    # *전략: "Government" -> "Public administration". "Law" -> "Jurisprudence".
    # ==================================================
    160: {"name": "Democracy", "keywords": ["Democracy", "Election", "Voting", "Parliament", "President", "Constitution", "Political freedom", "Government", "Republic", "Politics"]},
    161: {"name": "Government_Administration", "keywords": ["Government", "Public policy", "Law", "Bureaucracy", "Tax", "Public sector", "Public administration", "Regulation", "Official", "State (polity)"]},
    162: {"name": "Political_Leaders", "keywords": ["President", "Prime Minister", "Monarch", "Queen", "King", "Leadership", "Chancellor", "White House", "Head of state", "Political leader"]},
    163: {"name": "Parliamentary_Systems", "keywords": ["Parliament", "United States Congress", "Senate", "Legislature", "Member of parliament", "Legislator", "House of Representatives", "Debate", "Bill (law)", "Deliberative assembly"]},
    164: {"name": "Jurisprudence", "keywords": ["Law", "Court", "Judge", "Lawyer", "Justice", "Legal profession", "Trial", "Crime", "Supreme court", "Constitution"]},
    165: {"name": "Constitutional_Law", "keywords": ["Constitution", "United States Bill of Rights", "Constitutional amendment", "Rights", "Freedom of speech", "Law", "Supreme Court of the United States", "United States Constitution", "Founding Fathers of the United States", "Citizenship"]},
    166: {"name": "Political_Parties", "keywords": ["Political party", "Republican Party (United States)", "Democratic Party (United States)", "Conservatism", "Liberalism", "Political campaign", "Election", "Candidate", "Left-wing politics", "Right-wing politics"]},
    167: {"name": "Political_Ideologies", "keywords": ["Political ideology", "Liberalism", "Conservatism", "Socialism", "Communism", "Fascism", "Nationalism", "Capitalism", "Marxism", "Anarchism"]},
    168: {"name": "International_Relations", "keywords": ["International relations", "Diplomacy", "United Nations", "Ambassador", "Diplomatic mission", "Treaty", "Foreign policy", "Military alliance", "NATO", "Globalization"]},
    169: {"name": "Criminology", "keywords": ["Crime", "Police", "Prison", "Murder", "Theft", "Criminal", "Justice", "Criminal investigation", "Federal Bureau of Investigation", "Violence"]},
    170: {"name": "Education_Systems", "keywords": ["Education", "School", "University", "College", "Student", "Teacher", "Academic degree", "Learning", "Curriculum", "Campus"]},
    171: {"name": "Sociology_of_Family", "keywords": ["Family", "Marriage", "Parent", "Child", "Divorce", "Household", "Mother", "Father", "Kinship", "Wedding"]},
    172: {"name": "Human_Rights", "keywords": ["Human rights", "Political freedom", "Social equality", "Refugee", "Discrimination", "Amnesty International", "Rights", "Justice", "Activist", "Human rights violation"]},
    173: {"name": "Environmentalism", "keywords": ["Environmentalism", "Pollution", "Recycling", "Sustainability", "Climate change", "Green", "Waste", "Nature conservation", "Plastic", "Environmentally friendly"]},
    174: {"name": "Journalism", "keywords": ["Journalism", "News", "Newspaper", "Mass media", "Reporter", "Broadcasting", "Press", "Television", "Radio", "Fake news"]},
    175: {"name": "Social_Media", "keywords": ["Social media", "Facebook", "Twitter", "Instagram", "Internet", "Online", "Influencer", "Viral phenomenon", "Mobile app", "Social network"]},
    176: {"name": "Cultural_Studies", "keywords": ["Culture", "Tradition", "Convention (norm)", "Art", "Music", "Festival", "Language", "Religion", "Food", "Cultural heritage"]},
    177: {"name": "Gender_Studies", "keywords": ["Gender", "Woman", "Man", "Feminism", "LGBT", "Social equality", "Sexism", "Identity (social science)", "Rights", "Gender role"]},
    178: {"name": "Social_Welfare", "keywords": ["Welfare", "Poverty", "Social security", "Charity", "Aid", "Homelessness", "Social support", "Welfare state", "Social work", "Government aid"]},
    179: {"name": "Migration_Studies", "keywords": ["Immigration", "Human migration", "Refugee", "Border", "Travel visa", "Passport", "Diaspora", "Asylum", "Alien (law)", "Expatriate"]},

    # ==================================================
    # Cluster 10: Economy & Business (경제)
    # *전략: "Money" -> "Fiat money". "Business" -> "Corporate strategy". "Bank" -> "Commercial bank".
    # ==================================================
    180: {"name": "Macroeconomics", "keywords": ["Economics", "Economy", "Inflation", "Gross domestic product", "Recession", "Supply and demand", "Market (economics)", "Trade", "Economic growth", "Fiscal policy"]},
    181: {"name": "Monetary_Systems", "keywords": ["Currency", "Money", "United States dollar", "Euro", "Cash", "Exchange rate", "Banknote", "Coin", "Gold", "Central bank"]},
    182: {"name": "Banking", "keywords": ["Bank", "Loan", "Credit card", "Interest rate", "Mortgage loan", "Account", "Debt", "Federal Reserve", "Finance", "Automated teller machine"]},
    183: {"name": "Stock_Market", "keywords": ["Stock market", "Wall Street", "Share (finance)", "Investor", "Stock trading", "Dividend", "Stock market index", "Stock market crash", "Stockbroker", "S&P 500"]},
    184: {"name": "Corporate_Business", "keywords": ["Business", "Company", "Corporation", "Chief executive officer", "Management", "Profit (economics)", "Strategy", "Mergers and acquisitions", "Startup company", "Entrepreneurship"]},
    185: {"name": "Business_Management", "keywords": ["Management", "Leadership", "Manager", "Organization", "Employment", "Planning", "Team", "Strategy", "Decision-making", "Project"]},
    186: {"name": "Marketing", "keywords": ["Marketing", "Advertising", "Brand", "Consumer", "Sales", "Customer", "Product", "Digital marketing", "Promotion (marketing)", "Market research"]},
    187: {"name": "Tech_Industry", "keywords": ["Technology company", "Silicon Valley", "Software", "Apple Inc.", "Google", "Microsoft", "Amazon (company)", "Innovation", "Startup company", "Big Tech"]},
    188: {"name": "Industrial_Manufacturing", "keywords": ["Manufacturing", "Factory", "Production", "Industry", "Supply chain", "Assembly line", "Product", "Automotive industry", "Made in China", "Logistics"]},
    189: {"name": "Real_Estate", "keywords": ["Real estate", "Housing", "Property", "Renting", "Apartment", "Home", "Construction", "Mortgage loan", "Landlord", "Building"]},
    190: {"name": "Insurance", "keywords": ["Insurance", "Insurance policy", "Insurance premium", "Risk", "Health insurance", "Vehicle insurance", "Life insurance", "Claim", "Insurance coverage", "Underwriting"]},
    191: {"name": "Taxation", "keywords": ["Tax", "Income tax", "Internal Revenue Service", "Government revenue", "Tax deduction", "Corporate tax", "Government", "Audit", "Value-added tax", "Taxpayer"]},
    192: {"name": "Labor_Economics", "keywords": ["Labor", "Worker", "Trade union", "Strike action", "Wage", "Employment", "Job", "Unemployment", "Workforce", "Salary"]},
    193: {"name": "E_Commerce", "keywords": ["E-commerce", "Online shopping", "Amazon (company)", "Retail", "Delivery", "Website", "Customer", "Digital", "Sales", "eBay"]},
    194: {"name": "Startup_Ecosystem", "keywords": ["Startup company", "Entrepreneurship", "Venture capital", "Innovation", "Organizational founder", "Silicon Valley", "Unicorn (finance)", "Sales presentation", "Business plan", "Risk"]},
    195: {"name": "Energy_Sector", "keywords": ["Energy industry", "Petroleum", "Natural gas", "Petroleum", "Renewable energy", "Solar power", "Electricity", "Fuel", "Coal", "OPEC"]},
    196: {"name": "Tourism_Industry", "keywords": ["Tourism", "Travel", "Hotel", "Vacation", "Airline", "Tourist", "Resort", "Tourist destination", "Booking", "Hospitality industry"]},
    197: {"name": "Cryptocurrency", "keywords": ["Cryptocurrency", "Bitcoin", "Blockchain", "Ethereum", "Cryptocurrency wallet", "Mining", "Digital currency", "Token", "Decentralization", "Crypto"]},
    198: {"name": "Accounting", "keywords": ["Accounting", "Audit", "Financial statement", "Balance sheet", "Accountant", "Tax", "Bookkeeping", "Profit", "Asset", "Liability (financial accounting)"]},
    199: {"name": "Global_Trade", "keywords": ["International trade", "Globalization", "Export", "Import", "Tariff", "World Trade Organization", "Supply chain", "Economy", "Freight transport", "Intermodal container"]},

    # ==================================================
    # Cluster 11: Religion & Philosophy (종교/철학)
    # *전략: "God" -> "Theism". "Christianity" -> "New Testament", "Christian theology".
    # ==================================================
    200: {"name": "Christianity", "keywords": ["Christianity", "Jesus", "Bible", "Church", "Catholic Church", "Protestantism", "Pope", "Gospel", "Saint", "Christmas"]},
    201: {"name": "Islam", "keywords": ["Islam", "Muslim", "Muhammad", "Quran", "Mecca", "Mosque", "Ramadan", "Sunni Islam", "Shia Islam", "Allah"]},
    202: {"name": "Buddhism", "keywords": ["Buddhism", "Gautama Buddha", "Meditation", "Nirvana", "Zen", "Dalai Lama", "Monk", "Sutra", "Karma", "Temple"]},
    203: {"name": "Hinduism", "keywords": ["Hinduism", "Vedas", "Yoga", "Shiva", "Vishnu", "Karma", "Reincarnation", "Caste", "Ganges", "Diwali"]},
    204: {"name": "Judaism", "keywords": ["Judaism", "Torah", "Jew", "Israel", "Synagogue", "Rabbi", "Jerusalem", "Passover", "The Holocaust", "Hebrew language"]},
    205: {"name": "Theism", "keywords": ["God", "Deity", "Monotheism", "Polytheism", "Atheism", "Goddess", "Divinity", "Theology", "Creator deity", "Prayer"]},
    206: {"name": "Mythology", "keywords": ["Mythology", "Zeus", "Thor", "Hercules", "Dragon", "Legend", "Folklore", "Monster", "Hero", "Odin"]},
    207: {"name": "Metaphysics", "keywords": ["Metaphysics", "Reality", "Existence", "Mind", "Free will", "Philosophy", "Soul", "Mind–body dualism", "Consciousness", "Time"]},
    208: {"name": "Ethics", "keywords": ["Ethics", "Morality", "Justice", "Virtue", "Good and evil", "Utilitarianism", "Right", "Wrong", "Philosophy", "Immanuel Kant"]},
    209: {"name": "Ancient_Philosophy", "keywords": ["Plato", "Aristotle", "Socrates", "Stoicism", "Philosophy", "Ancient Greece", "Republic (Plato)", "Logic", "Wisdom", "Confucius"]},
    210: {"name": "Spirituality", "keywords": ["Spirituality", "Soul", "Mysticism", "Meditation", "New Age", "Ghost", "Afterlife", "Spirit", "Sacred", "Faith"]},
    211: {"name": "Secularism", "keywords": ["Secularism", "Atheism", "Humanism", "Science", "Skepticism", "Reason", "Irreligion", "State", "Rationalism", "Agnosticism"]},
    212: {"name": "Catholicism", "keywords": ["Catholic Church", "Vatican City", "Pope", "Priesthood", "Mass (liturgy)", "Saint", "Mary, mother of Jesus", "Bishop", "Cardinal (Catholic Church)", "Rome"]},
    213: {"name": "Monasticism", "keywords": ["Monastery", "Monk", "Nun", "Abbey", "Asceticism", "Hermit", "Convent", "Religious order", "Silence", "Vow"]},
    214: {"name": "Religious_Rituals", "keywords": ["Ritual", "Baptism", "Funeral", "Wedding", "Prayer", "Worship", "Ceremony", "Pilgrimage", "Sacrifice", "Tradition"]},
    215: {"name": "Theology", "keywords": ["Theology", "Doctrine", "Dogma", "Religious text", "Revelation", "Apologetics", "Faith", "Religion", "Scholar", "Study"]},
    216: {"name": "Existentialism", "keywords": ["Existentialism", "Jean-Paul Sartre", "Friedrich Nietzsche", "Albert Camus", "Absurdism", "Freedom", "Angst", "Meaning of life", "Philosophy", "Nihilism"]},
    217: {"name": "Eastern_Philosophy", "keywords": ["Confucianism", "Taoism", "Laozi", "Yin and yang", "Chinese philosophy", "Harmony", "Analects", "Zen", "Martial arts", "Wisdom"]},
    218: {"name": "Supernatural", "keywords": ["Supernatural", "Ghost", "Demon", "Angel", "Paranormal", "Magic (supernatural)", "Haunted house", "Spirit", "Exorcism", "Miracle"]},
    219: {"name": "Esotericism", "keywords": ["Occult", "Witchcraft", "Astrology", "Alchemy", "Magic (supernatural)", "Tarot", "Secret society", "Western esotericism", "Sorcery", "Mysticism"]},

    # ==================================================
    # Cluster 12: Literature & Language (문학/언어)
    # *전략: "Book" -> "Novel". "Writing" -> "Creative writing".
    # ==================================================
    220: {"name": "Novels", "keywords": ["Novel", "Fiction", "Story", "Book", "Plot (narrative)", "Character (arts)", "Narrative", "Bestseller", "Literature", "Protagonist"]},
    221: {"name": "Authorship", "keywords": ["Writer", "Author", "Novelist", "Playwright", "Poet", "Journalist", "Biography", "Pen name", "Literature", "Editing"]},
    222: {"name": "Poetry", "keywords": ["Poetry", "Poem", "Poet", "Rhyme", "Haiku", "Sonnet", "Verse (poetry)", "Metaphor", "Literature", "Stanza"]},
    223: {"name": "Shakespearean_Studies", "keywords": ["William Shakespeare", "Hamlet", "Romeo and Juliet", "Macbeth", "Play (theatre)", "Theatre", "Sonnet", "Globe Theatre", "Literature", "Drama"]},
    224: {"name": "Folklore", "keywords": ["Folklore", "Fairy tale", "Myth", "Legend", "Fable", "Brothers Grimm", "Storytelling", "Oral tradition", "Dragon", "Magic (supernatural)"]},
    225: {"name": "World_Languages", "keywords": ["Language", "English language", "Spanish language", "Chinese language", "French language", "Arabic language", "Dialect", "Grammar", "Translation", "Alphabet"]},
    226: {"name": "Linguistics", "keywords": ["Linguistics", "Grammar", "Syntax", "Phonology", "Semantics", "Noam Chomsky", "Language", "Word", "Speech", "Dialect"]},
    227: {"name": "Library_Science", "keywords": ["Library", "Book", "Librarian", "Archive", "Cataloging", "Dewey Decimal Classification", "Information", "Reading", "Collection", "Database"]},
    228: {"name": "Fantasy_Literature", "keywords": ["Fantasy", "Magic (supernatural)", "J. R. R. Tolkien", "Harry Potter", "Wizard", "Dragon", "Elf", "Middle-earth", "Game of Thrones", "Sword"]},
    229: {"name": "Sci_Fi_Literature", "keywords": ["Science fiction", "Outer space", "Extraterrestrial life", "Robot", "Time travel", "Star Wars", "Star Trek", "Future", "Dystopia", "Cyberpunk"]},
    230: {"name": "Mystery_Fiction", "keywords": ["Mystery fiction", "Detective", "Sherlock Holmes", "Crime", "Thriller (genre)", "Murder", "Investigation", "Agatha Christie", "Suspense", "Noir fiction"]},
    231: {"name": "Comics", "keywords": ["Comic book", "Graphic novel", "Superhero", "Marvel Comics", "DC Comics", "Batman", "Spider-Man", "Manga", "Superman", "Panel (comics)"]},
    232: {"name": "Journalism_Writing", "keywords": ["Journalism", "News", "Reporter", "Article (publishing)", "Interview", "Mass media", "Newspaper", "Editorial", "Headline", "News media"]},
    233: {"name": "Translation", "keywords": ["Translation", "Translator", "Language", "Interpreter", "Subtitle", "Dubbing (filmmaking)", "Dictionary", "Meaning (linguistics)", "Language localisation", "Foreign language"]},
    234: {"name": "Writing_Systems", "keywords": ["Writing system", "Alphabet", "Script", "Egyptian hieroglyphs", "Kanji", "Latin script", "Cyrillic script", "Calligraphy", "Letter (alphabet)", "Symbol"]},
    235: {"name": "Lexicography", "keywords": ["Dictionary", "Word", "Definition", "Vocabulary", "Thesaurus", "Etymology", "Language", "Spelling", "Lexicon", "Meaning (linguistics)"]},
    236: {"name": "Publishing", "keywords": ["Publishing", "Book", "Publisher", "Copyright", "Editing", "Print", "Bestseller", "Magazine", "ISBN", "Author"]},
    237: {"name": "Classic_Literature", "keywords": ["Classic", "Literature", "Charles Dickens", "Jane Austen", "Mark Twain", "Novel", "Masterpiece", "19th century", "Book", "Author"]},
    238: {"name": "Creative_Writing", "keywords": ["Writing", "Author", "Draft (document)", "Creative writing", "Essay", "Story", "Screenplay", "Pen", "Paper", "Text"]},
    239: {"name": "Rhetoric", "keywords": ["Public speaking", "Speech", "Debate", "Rhetoric", "Orator", "Presentation", "Communication", "Persuasion", "Lecture", "Voice"]},

    # ==================================================
    # Cluster 13: Visual Arts (시각예술)
    # *전략: "Art" -> "Visual arts". "Color" -> "Color theory".
    # ==================================================
    240: {"name": "Painting", "keywords": ["Painting", "Painter", "Art", "Oil painting", "Canvas", "Portrait", "Landscape painting", "Paintbrush", "Watercolor painting", "Artist"]},
    241: {"name": "Sculpture", "keywords": ["Sculpture", "Statue", "Marble", "Bronze", "Carving", "Artist", "Michelangelo", "David (Michelangelo)", "Monument", "Clay"]},
    242: {"name": "Architecture", "keywords": ["Architecture", "Building", "Architect", "Skyscraper", "Design", "House", "Cathedral", "Construction", "Structure", "Frank Lloyd Wright"]},
    243: {"name": "Museums", "keywords": ["Museum", "Art museum", "Louvre", "Exhibition", "Collection", "Curator", "British Museum", "Metropolitan Museum of Art", "Cultural artifact", "History"]},
    244: {"name": "Photography", "keywords": ["Photography", "Camera", "Photograph", "Photographer", "Camera lens", "Portrait", "Digital photography", "Image", "Landscape", "Canon Inc."]},
    245: {"name": "Modern_Art", "keywords": ["Modern art", "Abstract art", "Pablo Picasso", "Cubism", "Surrealism", "Pop art", "Andy Warhol", "Contemporary art", "Art museum", "Painting"]},
    246: {"name": "Renaissance_Art", "keywords": ["Renaissance", "Leonardo da Vinci", "Michelangelo", "Raphael", "Italy", "Art", "Painting", "Fresco", "Masterpiece", "Florence"]},
    247: {"name": "Drawing", "keywords": ["Drawing", "Sketch (drawing)", "Pencil", "Illustration", "Charcoal", "Artist", "Design", "Paper", "Cartoon", "Doodle"]},
    248: {"name": "Color_Theory", "keywords": ["Color", "Blue", "Red", "Green", "Yellow", "Rainbow", "Pigment", "Paint", "Spectrum", "Hue"]},
    249: {"name": "Graphic_Design", "keywords": ["Graphic design", "Logo", "Typography", "Brand", "Poster", "Designer", "Page layout", "Advertising", "Adobe Inc.", "Visual communication"]},
    250: {"name": "Fashion_Design", "keywords": ["Fashion", "Clothing", "Designer", "Model (person)", "Runway (fashion)", "Brand", "Style", "Dress", "Haute couture", "Fashion trend"]},
    251: {"name": "Ceramics", "keywords": ["Pottery", "Ceramic", "Clay", "Vase", "Kiln", "Craft", "Bowl", "Porcelain", "Art", "Ceramic glaze"]},
    252: {"name": "Street_Art", "keywords": ["Street art", "Graffiti", "Mural", "Banksy", "Spray paint", "Urban", "Wall", "Tag (graffiti)", "Artist", "Public art"]},
    253: {"name": "Animation", "keywords": ["Animation", "Cartoon", "Disney", "Pixar", "Anime", "Character (arts)", "Movie", "Computer-generated imagery", "Studio Ghibli", "3D computer graphics"]},
    254: {"name": "Filmmaking", "keywords": ["Filmmaking", "Film director", "Cinema", "Movie", "Camera", "Screenplay", "Film editing", "Hollywood", "Film producer", "Film"]},
    255: {"name": "Art_History", "keywords": ["Art history", "Art movement", "Baroque", "Impressionism", "Masterpiece", "Museum", "Artist", "Culture", "Painting", "Sculpture"]},
    256: {"name": "Impressionism", "keywords": ["Impressionism", "Claude Monet", "Vincent van Gogh", "Pierre-Auguste Renoir", "Painting", "France", "Light", "Art", "Landscape", "19th century"]},
    257: {"name": "Calligraphy", "keywords": ["Calligraphy", "Writing", "Ink", "Pen", "Script", "Art", "Lettering", "Chinese calligraphy", "Islamic calligraphy", "Handwriting"]},
    258: {"name": "Interior_Design", "keywords": ["Interior design", "Furniture", "Room", "Decoration", "Home", "Style", "Space", "Designer", "Page layout", "Color"]},
    259: {"name": "Jewelry", "keywords": ["Jewellery", "Diamond", "Gold", "Silver", "Ring (jewellery)", "Necklace", "Gemstone", "Luxury goods", "Fashion accessory", "Design"]},

    # ==================================================
    # Cluster 14: Music & Performance (공연예술)
    # *전략: "Song" -> "Musical composition". "Band" -> "Musical ensemble".
    # ==================================================
    260: {"name": "Classical_Music", "keywords": ["Classical music", "Wolfgang Amadeus Mozart", "Ludwig van Beethoven", "Johann Sebastian Bach", "Symphony", "Orchestra", "Piano", "Violin", "Composer", "Opera"]},
    261: {"name": "Pop_Music", "keywords": ["Pop music", "Singer", "Song", "Hit record", "Record chart", "Madonna", "Michael Jackson", "Taylor Swift", "Album", "Concert"]},
    262: {"name": "Rock_Music", "keywords": ["Rock music", "Band (rock and pop)", "Guitar", "The Beatles", "Elvis Presley", "Queen (band)", "Drum", "Concert", "Rock and roll", "Song"]},
    263: {"name": "Hip_Hop", "keywords": ["Hip hop", "Rapping", "Rapper", "Eminem", "Jay-Z", "Beat (music)", "Disc jockey", "Music", "Rhyme", "Culture"]},
    264: {"name": "Jazz", "keywords": ["Jazz", "Louis Armstrong", "Miles Davis", "Saxophone", "Trumpet", "Blues", "Improvisation", "Music", "New Orleans", "Band (rock and pop)"]},
    265: {"name": "Opera", "keywords": ["Opera", "Singer", "Aria", "Theatre", "Luciano Pavarotti", "Music", "Stage (theatre)", "Performance", "Voice", "Giuseppe Verdi"]},
    266: {"name": "Musicals", "keywords": ["Musical theatre", "Broadway theatre", "The Phantom of the Opera (1986 musical)", "Hamilton (musical)", "Song", "Stage (theatre)", "Dance", "Actor", "Performance", "Show (arts)"]},
    267: {"name": "Dance", "keywords": ["Dance", "Ballet", "Dancer", "Choreography", "Stage (theatre)", "Performance", "Rhythm", "Hip hop", "Tango", "Salsa (dance)"]},
    268: {"name": "Piano", "keywords": ["Piano", "Pianist", "Keyboard instrument", "Music", "Musical instrument", "Grand piano", "Frédéric Chopin", "Key (music)", "Chord", "Sonata"]},
    269: {"name": "Guitar", "keywords": ["Guitar", "Guitarist", "Electric guitar", "Acoustic guitar", "String (music)", "Rock music", "Band (rock and pop)", "Solo (music)", "Musical instrument", "Fender"]},
    270: {"name": "Violin", "keywords": ["Violin", "Violinist", "String (music)", "Orchestra", "Bow (music)", "Music", "Musical instrument", "Concerto", "Antonio Vivaldi", "Classical music"]},
    271: {"name": "Drums", "keywords": ["Drum", "Drummer", "Percussion instrument", "Beat (music)", "Rhythm", "Band (rock and pop)", "Cymbal", "Drum stick", "Musical instrument", "Rock music"]},
    272: {"name": "Electronic_Music", "keywords": ["Electronic music", "Disc jockey", "Techno", "House music", "Synthesizer", "Dance", "Rave", "Electronic dance music", "Nightclub", "Daft Punk"]},
    273: {"name": "Country_Music", "keywords": ["Country music", "Guitar", "Nashville, Tennessee", "Singer", "Song", "Cowboy", "Johnny Cash", "Dolly Parton", "Folk music", "United States"]},
    274: {"name": "Music_Theory", "keywords": ["Music theory", "Note", "Scale (music)", "Chord", "Rhythm", "Melody", "Harmony", "Key (music)", "Pitch (music)", "Tempo"]},
    275: {"name": "Concerts", "keywords": ["Concert", "Live music", "Music festival", "Stage (theatre)", "Concert tour", "Ticket (admission)", "Audience", "Performance", "Band (rock and pop)", "Stadium"]},
    276: {"name": "Choir", "keywords": ["Choir", "Singing", "Voice", "Music", "Harmony", "Church", "Vocal music", "Refrain", "Song", "Group"]},
    277: {"name": "Musical_Instruments", "keywords": ["Musical instrument", "Music", "Sound", "Orchestra", "Band (rock and pop)", "Play (activity)", "Woodwind instrument", "Brass instrument", "String instrument", "Percussion instrument"]},
    278: {"name": "K-Pop", "keywords": ["K-pop", "BTS", "Blackpink", "South Korea", "Teen idol", "Music video", "Song", "Dance", "Fan", "Group"]},
    279: {"name": "Music_Industry", "keywords": ["Music industry", "Record label", "Album", "Streaming media", "Spotify", "Grammy Awards", "Artist", "Record producer", "Copyright", "Sales"]},

    # ==================================================
    # Cluster 15: Media & Entertainment (엔터테인먼트)
    # *전략: "Movies" -> "Film industry". "Games" -> "Video game console".
    # ==================================================
    280: {"name": "Film_Industry", "keywords": ["Film", "Movie", "Cinema", "Hollywood", "Blockbuster (entertainment)", "Actor", "Film director", "Academy Awards", "Box office", "Projection screen"]},
    281: {"name": "Television", "keywords": ["Television", "Television show", "Television series", "Episode", "Sitcom", "Drama", "Reality television", "Television channel", "Broadcasting", "Game of Thrones"]},
    282: {"name": "Actors", "keywords": ["Actor", "Actress", "Celebrity", "Movie", "Hollywood", "Star", "Role", "Performance", "Film", "Award"]},
    283: {"name": "Video_Games", "keywords": ["Video game", "Gamer", "PlayStation", "Xbox", "Nintendo", "PC game", "Esports", "Gameplay", "Online game", "Minecraft"]},
    284: {"name": "Nintendo", "keywords": ["Nintendo", "Mario", "The Legend of Zelda", "Pokémon", "Nintendo Switch", "Game Boy", "Video game console", "Video game", "Japan", "Company"]},
    285: {"name": "PlayStation", "keywords": ["PlayStation", "Sony", "Video game console", "Video game", "Game controller", "PlayStation 5", "PlayStation 4", "Game", "Exclusive", "Brand"]},
    286: {"name": "Xbox", "keywords": ["Xbox", "Microsoft", "Video game console", "Halo (franchise)", "Video game", "Game controller", "Xbox Game Pass", "Gaming", "Brand", "Xbox Series X and Series S"]},
    287: {"name": "Anime", "keywords": ["Anime", "Manga", "Japan", "Animation", "Naruto", "One Piece", "Otaku", "Dragon Ball", "Television series", "Character (arts)"]},
    288: {"name": "Streaming_Services", "keywords": ["Streaming media", "Netflix", "YouTube", "Hulu", "Disney+", "Video", "Internet", "Subscription business model", "Movie", "Television series"]},
    289: {"name": "Disney", "keywords": ["The Walt Disney Company", "Mickey Mouse", "Disneyland", "Movie", "Animation", "Pixar", "Disney Princess", "Amusement park", "Marvel Entertainment", "Company"]},
    290: {"name": "Celebrity_Culture", "keywords": ["Celebrity", "Fame", "Star", "Famous", "Gossip", "Paparazzi", "Red carpet", "Influencer marketing", "Hollywood", "Icon"]},
    291: {"name": "Radio", "keywords": ["Radio", "Radio station", "Broadcasting", "Music", "News", "Disc jockey", "Antenna (radio)", "Frequency", "Frequency modulation", "Amplitude modulation"]},
    292: {"name": "Podcasts", "keywords": ["Podcast", "Audio", "Presenter", "Episode", "Spotify", "Apple", "Talk", "Radio", "Internet", "Television series"]},
    293: {"name": "Tabletop_Games", "keywords": ["Board game", "Chess", "Monopoly (game)", "Card game", "Dice", "Tabletop game", "Strategy", "Play (activity)", "Dungeons & Dragons", "Family"]},
    294: {"name": "Toys", "keywords": ["Toy", "Lego", "Doll", "Barbie", "Action figure", "Play (activity)", "Child", "Plastic", "Game", "Collectable"]},
    295: {"name": "Gambling", "keywords": ["Gambling", "Casino", "Poker", "Slot machine", "Betting", "Las Vegas", "Lottery", "Money", "Playing card", "Luck"]},
    296: {"name": "Circus", "keywords": ["Circus", "Clown", "Acrobatics", "Tent", "Performance", "Juggling", "Show (arts)", "Trapeze", "Entertainment", "Magic (supernatural)"]},
    297: {"name": "Magic_Tricks", "keywords": ["Magic (illusion)", "Magician (illusion)", "Illusion", "Card manipulation", "Harry Houdini", "Performance", "Trick", "Rabbit", "Wand", "Stage (theatre)"]},
    298: {"name": "Festivals", "keywords": ["Festival", "Music festival", "Carnival", "Celebration", "Parade", "Event", "Culture", "Party", "Holiday", "Crowd"]},
    299: {"name": "Awards", "keywords": ["Award", "Academy Awards", "Grammy Awards", "Prize", "Winner", "Trophy", "Ceremony", "Nobel Prize", "Medal", "Achievement"]},

    # ==================================================
    # Cluster 16: Sports (스포츠)
    # *전략: "Ball" -> "Soccer ball", "Basketball". "Team" -> "Sports team".
    # ==================================================
    300: {"name": "Soccer", "keywords": ["Association football", "Football", "FIFA", "World Cup", "Goal (sports)", "Premier League", "Lionel Messi", "Cristiano Ronaldo", "Sports team", "Ball"]},
    301: {"name": "Basketball", "keywords": ["Basketball", "National Basketball Association", "Michael Jordan", "LeBron James", "Los Angeles Lakers", "Ball", "Basket", "Sports team", "Slam dunk", "Court"]},
    302: {"name": "Baseball", "keywords": ["Baseball", "Major League Baseball", "Home run", "New York Yankees", "Baseball bat", "Pitcher", "World Series", "Ball", "Baseball field", "Inning"]},
    303: {"name": "Tennis", "keywords": ["Tennis", "Wimbledon Championships", "Roger Federer", "Rafael Nadal", "Serena Williams", "Grand Slam (tennis)", "Racquet", "Ball", "Court", "Open"]},
    304: {"name": "Golf", "keywords": ["Golf", "Tiger Woods", "PGA Tour", "Golf course", "Golf club", "Hole", "Masters Tournament", "Ball", "Green", "Tournament"]},
    305: {"name": "Olympics", "keywords": ["Olympic Games", "Gold medal", "Sportsperson", "Summer Olympic Games", "Winter Olympic Games", "Sport", "Event", "Ceremony", "Country", "Olympic torch"]},
    306: {"name": "American_Football", "keywords": ["American football", "National Football League", "Super Bowl", "Quarterback", "Touchdown", "Tom Brady", "Sports team", "Stadium", "Helmet", "Ball"]},
    307: {"name": "Boxing", "keywords": ["Boxing", "Muhammad Ali", "Mike Tyson", "Boxing ring", "Punch", "Champion", "Glove", "Fighting", "Knockout", "Sport"]},
    308: {"name": "Martial_Arts", "keywords": ["Martial arts", "Karate", "Judo", "Mixed martial arts", "Kung fu", "Ultimate Fighting Championship", "Black belt", "Fighting", "Self-defense", "Taekwondo"]},
    309: {"name": "Motor_Racing", "keywords": ["Auto racing", "Formula One", "NASCAR", "Car", "Driver", "Ferrari", "Speed", "Race track", "Grand Prix", "Race"]},
    310: {"name": "Swimming", "keywords": ["Swimming", "Swimmer", "Swimming pool", "Olympic Games", "Water", "Michael Phelps", "Race", "Sport", "Freestyle swimming", "Stroke"]},
    311: {"name": "Track_and_Field", "keywords": ["Sport of athletics", "Running", "Marathon", "Sprint (running)", "Usain Bolt", "Olympic Games", "Race", "Jump", "Track and field", "Runner"]},
    312: {"name": "Cricket", "keywords": ["Cricket", "Cricket bat", "Ball", "India", "England", "Australia", "Wicket", "Match", "Sport", "Sports team"]},
    313: {"name": "Rugby", "keywords": ["Rugby football", "Sports team", "Ball", "New Zealand", "Rugby World Cup", "Tackle", "Sport", "Field", "Scrum", "Goal (sports)"]},
    314: {"name": "Hockey", "keywords": ["Ice hockey", "National Hockey League", "Stanley Cup", "Hockey puck", "Ice", "Ice skating", "Sports team", "Goal (sports)", "Canada", "Hockey stick"]},
    315: {"name": "Cycling", "keywords": ["Cycling", "Bicycle", "Tour de France", "Bike", "Race", "Rider", "Sport", "Road", "Mountain bike", "Bicycle helmet"]},
    316: {"name": "Skiing", "keywords": ["Skiing", "Snow", "Winter", "Mountain", "Alpine skiing", "Snowboarding", "Resort", "Sport", "Slope", "Olympic Games"]},
    317: {"name": "Wrestling", "keywords": ["Wrestling", "WWE", "Professional wrestling", "Wrestling ring", "Hulk Hogan", "Dwayne Johnson", "Match", "Champion", "Entertainment", "Sport"]},
    318: {"name": "Surfing", "keywords": ["Surfing", "Surfboard", "Wind wave", "Ocean", "Beach", "Surfer", "Hawaii", "Sport", "Water", "Board"]},
    319: {"name": "Gymnastics", "keywords": ["Gymnastics", "Olympic Games", "Simone Biles", "Floor", "Vault (gymnastics)", "Balance beam", "Sportsperson", "Sport", "Flexible", "Gold medal"]},

    # ==================================================
    # Cluster 17: Transportation (교통/운송)
    # *전략: "Roads" -> "Highway engineering". "Car" -> "Automobile".
    # ==================================================
    320: {"name": "Automobiles", "keywords": ["Car", "Automobile", "Vehicle", "Toyota", "Ford Motor Company", "Internal combustion engine", "Driving", "Sedan (automobile)", "Road", "Traffic"]},
    321: {"name": "Electric_Vehicles", "keywords": ["Electric car", "Tesla, Inc.", "Electric vehicle", "Electric battery", "Elon Musk", "Battery charger", "Hybrid vehicle", "Vehicle", "Green", "Future"]},
    322: {"name": "Trucking", "keywords": ["Truck", "Cargo", "Freight transport", "Transport", "Truck driver", "Logistics", "Semi-trailer truck", "Road", "Shipping", "Delivery"]},
    323: {"name": "Buses", "keywords": ["Bus", "Public transport", "City", "Train station", "Passenger", "Route", "School bus", "Vehicle", "Transit", "Travel"]},
    324: {"name": "Motorcycles", "keywords": ["Motorcycle", "Harley-Davidson", "Bike", "Internal combustion engine", "Motorcycle rider", "Motorcycle helmet", "Racing", "Yamaha Motor Company", "Honda", "Vehicle"]},
    325: {"name": "Bicycles", "keywords": ["Bicycle", "Bike", "Cycling", "Ride", "Bicycle pedal", "Wheel", "Transport", "City", "Lane", "Gear"]},
    326: {"name": "Rail_Transport", "keywords": ["Train", "Railway", "Railroad", "Train station", "Locomotive", "Railroad track", "High-speed rail", "Passenger", "Rapid transit", "Steam"]},
    327: {"name": "Rapid_Transit", "keywords": ["Rapid transit", "Metro", "Underground", "Tube", "Train station", "Train", "City", "Transit", "London", "New York City"]},
    328: {"name": "Aviation", "keywords": ["Airplane", "Aircraft", "Boeing", "Airbus", "Flight", "Jet engine", "Aviation", "Aircraft pilot", "Travel", "Wing"]},
    329: {"name": "Helicopters", "keywords": ["Helicopter", "Rotor", "Aircraft", "Flight", "Aircraft pilot", "Aviation", "Rescue", "Military", "Blade", "Vertical"]},
    330: {"name": "Airports", "keywords": ["Airport", "Airport terminal", "Runway", "Flight", "Airline", "Travel", "Passenger", "Gate", "Security", "Baggage"]},
    331: {"name": "Maritime_Transport", "keywords": ["Ship", "Boat", "Watercraft", "Sea", "Ocean", "Navy", "Cargo", "Sailing", "Captain", "Port"]},
    332: {"name": "Cruise_Industry", "keywords": ["Cruise ship", "Vacation", "Travel", "Tourism", "Ocean", "Passenger", "Luxury", "Deck", "Titanic", "Holiday"]},
    333: {"name": "Submarines", "keywords": ["Submarine", "Navy", "Underwater", "Boat", "Nuclear weapon", "Sonar", "Ocean", "Warship", "Dive", "Periscope"]},
    334: {"name": "Space_Shuttles", "keywords": ["Spacecraft", "Rocket", "NASA", "SpaceX", "Launch", "Orbit", "Outer space", "Mission", "Satellite", "Astronaut"]},
    335: {"name": "Road_Infrastructure", "keywords": ["Road", "Highway", "Street", "Traffic", "Route", "Driving", "Road surface", "Infrastructure", "Interstate Highway System", "Asphalt"]},
    336: {"name": "Bridges", "keywords": ["Bridge", "Golden Gate Bridge", "Construction", "River", "Engineering", "Structure", "Span", "Crossing", "Steel", "Suspension bridge"]},
    337: {"name": "Tunnels", "keywords": ["Tunnel", "Underground", "Construction", "Train", "Road", "Engineering", "Channel Tunnel", "Digging", "Mountain", "Rapid transit"]},
    338: {"name": "Ports", "keywords": ["Port", "Harbor", "Ship", "Cargo", "Intermodal container", "Trade", "Dock (maritime)", "Sea", "Shipping", "Coast"]},
    339: {"name": "Navigation", "keywords": ["Navigation", "Global Positioning System", "Map", "Compass", "Satellite", "Direction", "Location", "Route", "Travel", "Sea"]},

    # ==================================================
    # Cluster 18: Technology & Engineering (공학)
    # *전략: "Tools" -> "Hand tool". "Materials" -> "Materials science".
    # ==================================================
    340: {"name": "Civil_Engineering", "keywords": ["Civil engineering", "Construction", "Infrastructure", "Building", "Bridge", "Road", "Dam", "Concrete", "Engineer", "Structure"]},
    341: {"name": "Robotics", "keywords": ["Robot", "Robotics", "Artificial intelligence", "Machine", "Automation", "Android (robot)", "Technology", "Future", "Boston Dynamics", "Engineering"]},
    342: {"name": "Drones", "keywords": ["Unmanned aerial vehicle", "UAV", "Camera", "Flying", "Aircraft", "Remote control", "Technology", "Military", "Photography", "Propeller"]},
    343: {"name": "Battery_Tech", "keywords": ["Battery", "Lithium-ion battery", "Energy", "Electric power", "Battery charger", "Electricity", "Energy storage", "Cell", "Device", "Volt"]},
    344: {"name": "Solar_Energy", "keywords": ["Solar energy", "Solar panel", "Sun", "Renewable energy", "Electricity", "Green", "Electric power", "Photovoltaics", "Clean", "Farm"]},
    345: {"name": "Wind_Energy", "keywords": ["Wind power", "Wind turbine", "Renewable energy", "Electricity", "Farm", "Green", "Blade", "Energy", "Electric generator", "Clean"]},
    346: {"name": "Nuclear_Engineering", "keywords": ["Nuclear power", "Nuclear reactor", "Energy", "Uranium", "Electricity", "Radiation", "Power station", "Nuclear fission", "Atom", "Chernobyl disaster"]},
    347: {"name": "Consumer_Electronics", "keywords": ["Gadget", "Electronics", "Technology", "Device", "Smartwatch", "Innovation", "Tech", "Consumer", "Portable", "Tool"]},
    348: {"name": "Imaging_Technology", "keywords": ["Camera", "Photography", "Camera lens", "Digital", "Image", "Video", "Sensor", "Canon Inc.", "Nikon", "Sony"]},
    349: {"name": "Mobile_Technology", "keywords": ["Smartphone", "Mobile phone", "IPhone", "Android (operating system)", "Samsung", "Apple Inc.", "Mobile app", "Mobile device", "Touchscreen", "Communication"]},
    350: {"name": "Computer_Hardware", "keywords": ["Computer", "Computer hardware", "Central processing unit", "Random-access memory", "Motherboard", "Graphics processing unit", "Microprocessor", "Personal computer", "Integrated circuit", "Component"]},
    351: {"name": "Internet", "keywords": ["Internet", "World Wide Web", "Online", "Computer network", "Wi-Fi", "Broadband", "Connection", "Website", "Router (computing)", "Data"]},
    352: {"name": "3D_Printing", "keywords": ["3D printing", "Printer", "Manufacturing", "Plastic", "Design", "Model", "Layer", "Technology", "Maker culture", "Prototype"]},
    353: {"name": "Nanotechnology", "keywords": ["Nanotechnology", "Nanoscopic scale", "Microscope", "Atom", "Materials science", "Science", "Small", "Technology", "Future", "Particle"]},
    354: {"name": "Photonics", "keywords": ["Laser", "Light", "Light beam", "Technology", "Physics", "Optics", "Cutting", "Energy", "Photon", "Science"]},
    355: {"name": "Materials_Science", "keywords": ["Materials science", "Metal", "Plastic", "Polymer", "Ceramic", "Glass", "Composite material", "Strong", "Engineering", "Steel"]},
    356: {"name": "Invention", "keywords": ["Invention", "Inventor", "Patent", "Innovation", "Technology", "Idea", "Discovery", "History", "Creativity", "Product"]},
    357: {"name": "Manufacturing", "keywords": ["Manufacturing", "Factory", "Production", "Industry", "Assembly line", "Product", "Machine", "Process", "Worker", "Goods"]},
    358: {"name": "Automotive_Engineering", "keywords": ["Engine", "Electric motor", "Car", "Piston", "Horsepower", "Fuel", "Cylinder (engine)", "Mechanic", "Automobile", "Combustion"]},
    359: {"name": "Hardware_Tools", "keywords": ["Tool", "Hammer", "Drill", "Wrench", "Screwdriver", "Construction", "Repair", "Computer hardware", "Equipment", "Do it yourself"]},

    # ==================================================
    # Cluster 19: Computing & AI (컴퓨터과학)
    # *전략: "Apps" -> "Mobile app". "Code" -> "Source code".
    # ==================================================
    360: {"name": "Artificial_Intelligence", "keywords": ["Artificial intelligence", "AI", "Machine learning", "Robot", "Computer", "Future", "Neural network", "Alan Turing", "Intelligence", "Chatbot"]},
    361: {"name": "Machine_Learning", "keywords": ["Machine learning", "Deep learning", "Algorithm", "Data", "Neural network", "Training", "Model", "Artificial intelligence", "Computer", "Learning"]},
    362: {"name": "Software_Engineering", "keywords": ["Software", "Computer program", "Mobile app", "Source code", "Software developer", "Application software", "Computer", "System", "Microsoft", "Engineering"]},
    363: {"name": "Programming", "keywords": ["Computer programming", "Source code", "Python (programming language)", "Java (programming language)", "C++", "Software developer", "Programming language", "Scripting language", "Programmer", "Computer"]},
    364: {"name": "Cybersecurity", "keywords": ["Computer security", "Hacker", "Computer virus", "Malware", "Password", "Security", "Encryption", "Attack", "Internet", "Firewall (computing)"]},
    365: {"name": "Data_Science", "keywords": ["Data science", "Data", "Big data", "Analytics", "Statistics", "Information", "Analysis", "Database", "Algorithm", "Scientist"]},
    366: {"name": "Cloud_Computing", "keywords": ["Cloud computing", "Server (computing)", "Data", "Amazon Web Services", "Microsoft Azure", "Internet", "Computer data storage", "Google Cloud Platform", "Service", "Web hosting service"]},
    367: {"name": "Semiconductors", "keywords": ["Integrated circuit", "Microprocessor", "Silicon", "Intel", "Semiconductor", "Technology", "Computer", "Electronic circuit", "Transistor", "Computer hardware"]},
    368: {"name": "Operating_Systems", "keywords": ["Operating system", "Windows", "Linux", "macOS", "Software", "Computer", "Microsoft", "Apple Inc.", "System", "Android (operating system)"]},
    369: {"name": "Web_Development", "keywords": ["Web development", "HTML", "Website", "Internet", "Source code", "CSS", "JavaScript", "Software developer", "Web browser", "Design"]},
    370: {"name": "Mobile_Apps", "keywords": ["Mobile app", "Application software", "Smartphone", "IPhone", "Android (operating system)", "Software", "Video game", "App store", "Download", "User"]},
    371: {"name": "Virtual_Reality", "keywords": ["Virtual reality", "VR", "Audio headset", "Oculus (brand)", "3D computer graphics", "Simulation", "Gaming", "Metaverse", "Augmented reality", "Technology"]},
    372: {"name": "Algorithms", "keywords": ["Algorithm", "Mathematics", "Computer science", "Logic", "Source code", "Problem", "Sorting algorithm", "Search algorithm", "Google", "Process"]},
    373: {"name": "Cryptography", "keywords": ["Cryptography", "Encryption", "Source code", "Security", "Secret", "Blockchain", "Bitcoin", "Mathematics", "Privacy", "Key (cryptography)"]},
    374: {"name": "Computer_Networking", "keywords": ["Computer network", "Internet", "Wi-Fi", "Router (computing)", "Connection", "IP address", "Server (computing)", "Data", "Communication", "Local area network"]},
    375: {"name": "Social_Networking", "keywords": ["Social media", "Facebook", "Twitter", "Instagram", "TikTok", "Mobile app", "Internet", "User", "UserProfile", "Social network"]},
    376: {"name": "Search_Technology", "keywords": ["Search engine", "Google", "Microsoft Bing", "Internet", "World Wide Web", "Search", "Information", "Result", "Query", "Website"]},
    377: {"name": "Email", "keywords": ["Email", "Message", "Inbox", "Email spam", "Communication", "Internet", "Gmail", "Address", "Send", "Mail"]},
    378: {"name": "Open_Source", "keywords": ["Open source", "Linux", "Software", "Source code", "Community", "Free", "GitHub", "Project", "Software developer", "License"]},
    379: {"name": "High_Performance_Computing", "keywords": ["Supercomputer", "Computer", "Fast", "Processing", "Calculation", "Science", "Research", "Data", "Simulation", "Technology"]},

    # ==================================================
    # Cluster 20: Fundamental Science (기초과학)
    # *전략: "Science" -> "Scientific method". "Light" -> "Photon", "Optics".
    # ==================================================
    380: {"name": "Physics", "keywords": ["Physics", "Force", "Energy", "Motion", "Isaac Newton", "Matter", "Albert Einstein", "Science", "Law", "Gravity"]},
    381: {"name": "Chemistry", "keywords": ["Chemistry", "Chemical element", "Atom", "Molecule", "Chemical reaction", "Chemical substance", "Acid", "Chemical compound", "Science", "Laboratory"]},
    382: {"name": "Biology", "keywords": ["Biology", "Life", "Cell (biology)", "Organism", "DNA", "Species", "Animal", "Plant", "Science", "Nature"]},
    383: {"name": "Mathematics", "keywords": ["Mathematics", "Math", "Number", "Equation", "Algebra", "Geometry", "Calculus", "Mathematical proof", "Logic", "Formula"]},
    384: {"name": "Algebra", "keywords": ["Algebra", "Equation", "Variable (mathematics)", "Mathematics", "X", "Formula", "Number", "Linearity", "Solution", "Polynomial"]},
    385: {"name": "Geometry", "keywords": ["Geometry", "Shape", "Triangle", "Circle", "Angle", "Mathematics", "Euclid", "Point (geometry)", "Line (geometry)", "Polygon"]},
    386: {"name": "Calculus", "keywords": ["Calculus", "Derivative", "Integral", "Mathematics", "Isaac Newton", "Limit (mathematics)", "Rate", "Change", "Function (mathematics)", "Gottfried Wilhelm Leibniz"]},
    387: {"name": "Statistics", "keywords": ["Statistics", "Data", "Probability", "Average", "Graph (discrete mathematics)", "Analysis", "Mathematics", "Trend", "Survey (human research)", "Probability distribution"]},
    388: {"name": "Atomic_Physics", "keywords": ["Atom", "Atomic nucleus", "Electron", "Proton", "Neutron", "Physics", "Chemistry", "Chemical element", "Particle", "Quantum mechanics"]},
    389: {"name": "Molecular_Chemistry", "keywords": ["Molecule", "Atom", "Chemical substance", "Chemical bond", "Chemistry", "Structure", "Water", "Chemical compound", "DNA", "Particle"]},
    390: {"name": "Periodic_Table", "keywords": ["Periodic table", "Chemical element", "Chemistry", "Hydrogen", "Oxygen", "Gold", "Metal", "Symbol", "Gas", "Chart"]},
    391: {"name": "Quantum_Mechanics", "keywords": ["Quantum mechanics", "Physics", "Particle", "Erwin Schrödinger", "Wave", "Scientific theory", "Atom", "Energy", "Electron", "Uncertainty principle"]},
    392: {"name": "Gravitation", "keywords": ["Gravity", "Force", "Isaac Newton", "Physics", "Earth", "Orbit", "Mass", "Outer space", "Albert Einstein", "Falling"]},
    393: {"name": "Optics", "keywords": ["Light", "Photon", "Optics", "Physics", "Color", "Wave", "Reflection (physics)", "Laser", "Speed", "Prism"]},
    394: {"name": "Acoustics", "keywords": ["Sound", "Wave", "Audio", "Noise", "Physics", "Frequency", "Hearing", "Music", "Vibration", "Speed"]},
    395: {"name": "Thermodynamics", "keywords": ["Thermodynamics", "Heat", "Energy", "Temperature", "Physics", "Entropy", "Engine", "Gas", "Law", "Hot"]},
    396: {"name": "Electricity", "keywords": ["Electricity", "Electric current", "Voltage", "Electric power", "Electron", "Electronic circuit", "Energy", "Lightning", "Physics", "Battery"]},
    397: {"name": "Magnetism", "keywords": ["Magnetism", "Magnet", "Field (physics)", "Compass", "Magnetic pole", "Physics", "Attract", "Metal", "Iron", "Force"]},
    398: {"name": "Scientific_Method", "keywords": ["Science", "Experiment", "Research", "Scientist", "Scientific theory", "Fact", "Discovery", "Knowledge", "Scientific method", "Study"]},
    399: {"name": "Experimental_Science", "keywords": ["Experiment", "Laboratory", "Test", "Science", "Research", "Result", "Scientific method", "Hypothesis", "Data", "Trial"]}
}