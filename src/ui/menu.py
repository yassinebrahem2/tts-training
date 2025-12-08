"""
Interactive menu system for TTS training pipeline.
Provides a clean, user-friendly interface for navigating pipeline operations.
"""

from dataclasses import dataclass
from typing import Callable, Optional, List
import sys


@dataclass
class MenuOption:
    """Represents a single menu option"""
    key: str
    label: str
    description: str
    action: Optional[Callable] = None
    submenu: Optional['Menu'] = None
    
    def __post_init__(self):
        """Validate that either action or submenu is provided"""
        if self.action is None and self.submenu is None:
            raise ValueError(f"MenuOption '{self.label}' must have either action or submenu")
        if self.action is not None and self.submenu is not None:
            raise ValueError(f"MenuOption '{self.label}' cannot have both action and submenu")


class Menu:
    """
    Interactive menu system with support for submenus and navigation.
    Follows separation of concerns by handling only UI logic.
    """
    
    def __init__(
        self,
        title: str,
        options: List[MenuOption],
        show_back: bool = False,
        show_exit: bool = True
    ):
        """
        Initialize menu.
        
        Args:
            title: Menu title to display
            options: List of MenuOption objects
            show_back: Whether to show "Back" option
            show_exit: Whether to show "Exit" option
        """
        self.title = title
        self.options = options
        self.show_back = show_back
        self.show_exit = show_exit
        self._validate_options()
    
    def _validate_options(self):
        """Validate menu options have unique keys"""
        keys = [opt.key for opt in self.options]
        reserved_keys = []
        
        if self.show_back:
            reserved_keys.append('b')
        if self.show_exit:
            reserved_keys.append('q')
        
        # Check for duplicates
        if len(keys) != len(set(keys)):
            duplicates = [k for k in keys if keys.count(k) > 1]
            raise ValueError(f"Duplicate menu option keys: {set(duplicates)}")
        
        # Check for conflicts with reserved keys
        conflicts = set(keys) & set(reserved_keys)
        if conflicts:
            raise ValueError(f"Menu option keys conflict with reserved keys: {conflicts}")
    
    def display(self):
        """Display the menu"""
        print("\n" + "=" * 70)
        print(self.title.center(70))
        print("=" * 70)
        print()
        
        for option in self.options:
            print(f"  {option.key}) {option.label}")
            if option.description:
                print(f"     {option.description}")
            print()
        
        if self.show_back:
            print(f"  b) Back to previous menu")
            print()
        
        if self.show_exit:
            print(f"  q) Exit program")
            print()
    
    def get_choice(self) -> str:
        """
        Get user's menu choice.
        
        Returns:
            Selected option key
        """
        valid_keys = [opt.key for opt in self.options]
        if self.show_back:
            valid_keys.append('b')
        if self.show_exit:
            valid_keys.append('q')
        
        while True:
            choice = input("Select an option: ").strip().lower()
            
            if choice in valid_keys:
                return choice
            
            print(f"❌ Invalid choice. Please select from: {', '.join(valid_keys)}")
    
    def run(self) -> bool:
        """
        Display menu and handle user choice.
        
        Returns:
            True to continue, False to exit/go back
        """
        while True:
            self.display()
            choice = self.get_choice()
            
            # Handle special keys
            if choice == 'q':
                if self.confirm_exit():
                    print("\nExiting...")
                    sys.exit(0)
                continue
            
            if choice == 'b':
                return False  # Go back
            
            # Find and execute option
            for option in self.options:
                if option.key == choice:
                    if option.action:
                        try:
                            option.action()
                        except KeyboardInterrupt:
                            print("\n\n⚠️  Operation interrupted by user")
                            if not self.ask_yes_no("Return to menu?", default=True):
                                sys.exit(0)
                        except Exception as e:
                            print(f"\n❌ Error: {e}")
                            import traceback
                            traceback.print_exc()
                            print("\nPress Enter to return to menu...")
                            input()
                    elif option.submenu:
                        # Run submenu, if it returns False, continue with current menu
                        option.submenu.run()
                    
                    break
            
            # After action completes, return to menu (continue loop)
    
    @staticmethod
    def confirm_exit() -> bool:
        """Ask user to confirm exit"""
        return Menu.ask_yes_no("Are you sure you want to exit?", default=False)
    
    @staticmethod
    def ask_yes_no(question: str, default: bool = False) -> bool:
        """
        Ask user a yes/no question.
        
        Args:
            question: Question to ask
            default: Default answer if user presses Enter
            
        Returns:
            True for yes, False for no
        """
        default_str = "Y/n" if default else "y/N"
        while True:
            response = input(f"{question} ({default_str}): ").strip().lower()
            if response == '':
                return default
            if response in ['y', 'yes']:
                return True
            if response in ['n', 'no']:
                return False
            print("Please answer 'y' or 'n'")
    
    @staticmethod
    def pause(message: str = "\nPress Enter to continue..."):
        """Pause and wait for user input"""
        input(message)
